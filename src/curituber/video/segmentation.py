"""Segmentación y seguimiento multi-personaje en video con SAM 2.1 Hiera-Tiny (100 % ONNX).

Ejecuta el pipeline completo de memoria temporal de SAM 2.1 (`vision_encoder`, `mask_decoder`,
`memory_encoder`, `memory_attention` y `pointer_tpos`) compartiendo el encoder visual entre todos
los personajes del mismo plano. Soporta propagación bidireccional desde cualquier frame inicial
y relleno denso por flujo óptico cuando se usa `stride > 1` en CPU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from curituber.assets.models import MODEL_SPECS, SAM21_MODEL_KEYS, get_models_dir
from curituber.avatar.onnx_runner import _select_providers
from curituber.video.contracts import PointPrompt, Shot, TargetSpec
from curituber.video.io import VideoFrameReader

_GPU_PROVIDERS = frozenset({"CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"})
_FLOW_MAX_W = 320


@dataclass(frozen=True)
class FrameEmbedding:
    """Salida reutilizable de `vision_encoder.onnx` para un frame (compartida entre personajes)."""

    feats0: np.ndarray  # (1, 32, 256, 256)
    feats1: np.ndarray  # (1, 64, 128, 128)
    feats2: np.ndarray  # (1, 256, 64, 64)
    feats2_no_mem: np.ndarray  # (1, 256, 64, 64)
    vision_pos_embed: np.ndarray  # (1, 256, 64, 64)
    width: int
    height: int


@dataclass
class _ObjectMemory:
    """Banco de memoria temporal de SAM 2.1 para un personaje dentro de un recorrido."""

    cond_tokens: np.ndarray  # (4096, 1, 64)
    cond_pos: np.ndarray  # (4096, 1, 64)
    cond_ptr: np.ndarray  # (4, 1, 64)
    recent_mem: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    recent_ptrs: list[tuple[int, np.ndarray]] = field(default_factory=list)


def prompts_signature(target: TargetSpec, shot: Shot) -> str:
    """Huella estable de los clics y frame inicial de un objetivo para validar caché de máscaras."""
    payload = {
        "shot": [shot.index, shot.start_frame, shot.end_frame],
        "init_frame": target.init_frame,
        "prompts": [[round(p.x, 4), round(p.y, 4), bool(p.positive)] for p in target.prompts],
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def resolve_sam21_paths(models_dir: Path | None = None) -> dict[str, Path]:
    """Devuelve rutas locales a los archivos ONNX/JSON de SAM 2.1 Tiny."""
    base = get_models_dir(models_dir)
    return {k: base / MODEL_SPECS[k].filename for k in SAM21_MODEL_KEYS}


def sam21_models_present(models_dir: Path | None = None) -> bool:
    """True si los 6 archivos de SAM 2.1 Tiny ya existen en disco."""
    return all(p.is_file() for p in resolve_sam21_paths(models_dir).values())


def _providers_with_low_vram_options(providers: list[str]) -> list[str | tuple[str, dict[str, str]]]:
    """Configura CUDAExecutionProvider para evitar reservas excesivas en GPUs de 4 GB VRAM."""
    configured: list[str | tuple[str, dict[str, str]]] = []
    for p in providers:
        if p == "CUDAExecutionProvider":
            configured.append(
                (
                    p,
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            )
        else:
            configured.append(p)
    return configured


def _open_session(model_path: Path, providers: list[str]) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    configured = _providers_with_low_vram_options(providers)
    try:
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=configured)
    except Exception:
        if providers == ["CPUExecutionProvider"]:
            raise
        return ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )


def _warp_mask_with_flow(mask_f: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Deforma una máscara `(H, W)` float32 usando flujo óptico `(H, W, 2)` desde `src -> dst`."""
    fh, fw = flow.shape[:2]
    mh, mw = mask_f.shape[:2]
    m_small = cv2.resize(mask_f, (fw, fh), interpolation=cv2.INTER_LINEAR)
    grid_x, grid_y = np.meshgrid(
        np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32)
    )
    # `flow` mapea dst -> src si se calculó calcOpticalFlowFarneback(dst, src):
    # `dst(x, y) <- src(x + flow_x, y + flow_y)`.
    warped = cv2.remap(
        m_small,
        grid_x + flow[:, :, 0],
        grid_y + flow[:, :, 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    if (fw, fh) == (mw, mh):
        return warped
    return cv2.resize(warped, (mw, mh), interpolation=cv2.INTER_LINEAR)


def _fill_masks_optical_flow(
    grays_small: list[np.ndarray],
    masks: np.ndarray,
    scores: np.ndarray,
    keyframes: list[int],
) -> None:
    """Interpola máscaras entre keyframes SAM 2.1 usando flujo óptico bidireccional (cero escalones)."""
    if len(keyframes) < 2:
        if len(keyframes) == 1:
            k0 = keyframes[0]
            masks[:] = masks[k0]
            scores[:] = scores[k0]
        return

    kf = sorted(set(keyframes))
    n = masks.shape[0]
    if kf[0] > 0:
        masks[: kf[0]] = masks[kf[0]]
        scores[: kf[0]] = scores[kf[0]]
    if kf[-1] < n - 1:
        masks[kf[-1] + 1 :] = masks[kf[-1]]
        scores[kf[-1] + 1 :] = scores[kf[-1]]

    for a, b in zip(kf[:-1], kf[1:], strict=False):
        gap = b - a
        if gap <= 1:
            continue
        ma = (masks[a] > 0).astype(np.float32)
        mb = (masks[b] > 0).astype(np.float32)
        if not np.any(ma) and not np.any(mb):
            masks[a + 1 : b] = 0
            scores[a + 1 : b] = 0.0
            continue

        # Propagación hacia delante (`a -> b-1`): flujo `cur -> prev` para remapear `prev` en `cur`.
        fwd_list: list[np.ndarray] = []
        cur_m = ma
        for f in range(a + 1, b):
            flow = cv2.calcOpticalFlowFarneback(
                grays_small[f], grays_small[f - 1], None, 0.5, 2, 13, 2, 5, 1.1, 0
            )
            cur_m = _warp_mask_with_flow(cur_m, flow)
            fwd_list.append(cur_m)

        # Propagación hacia atrás (`b -> a+1`): flujo `cur -> next` para remapear `next` en `cur`.
        bwd_list: list[np.ndarray] = []
        cur_m = mb
        for f in range(b - 1, a, -1):
            flow = cv2.calcOpticalFlowFarneback(
                grays_small[f], grays_small[f + 1], None, 0.5, 2, 13, 2, 5, 1.1, 0
            )
            cur_m = _warp_mask_with_flow(cur_m, flow)
            bwd_list.append(cur_m)
        bwd_list.reverse()

        sa, sb = float(scores[a]), float(scores[b])
        for k, f in enumerate(range(a + 1, b)):
            t = (k + 1) / float(gap)
            blended = (1.0 - t) * fwd_list[k] + t * bwd_list[k]
            masks[f] = np.where(blended >= 0.48, 255, 0).astype(np.uint8)
            scores[f] = (1.0 - t) * sa + t * sb


class Sam21VideoSegmenter:
    """Segmentador y tracker de video SAM 2.1 Hiera-Tiny en ONNX Runtime (sin PyTorch)."""

    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        prefer_gpu: bool = True,
        load_memory_modules: bool = True,
    ) -> None:
        paths = resolve_sam21_paths(models_dir)
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Faltan archivos de SAM 2.1 Tiny ONNX: {', '.join(missing)}")

        const = json.loads(paths["sam21_const"].read_text(encoding="utf-8"))
        self.image_size: int = int(const.get("image_size", 1024))
        self.num_maskmem: int = int(const.get("num_maskmem", 7))
        self.max_pointers: int = int(const.get("max_object_pointers", 16))
        self._tpos_enc = np.asarray(const["memory_temporal_positional_encoding"], dtype=np.float32)
        self._mean = np.asarray(const.get("image_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        self._std = np.asarray(const.get("image_std", [0.229, 0.224, 0.225]), dtype=np.float32)

        self._paths = paths
        self._providers = _select_providers(prefer_gpu)
        self._load_memory_modules = bool(load_memory_modules)

        # Para `video_picker` (`load_memory_modules=False`) cargamos visión + decoder juntos.
        # Para `track_shot` (`load_memory_modules=True`) cargamos visión y memoria en fases
        # separadas para no superar 2 GB de VRAM en GPUs de 4 GB (p. ej. RTX 3050 Laptop).
        self._vision: ort.InferenceSession | None = None
        self._decoder: ort.InferenceSession | None = None
        self._mem_enc: ort.InferenceSession | None = None
        self._mem_attn: ort.InferenceSession | None = None
        self._ptr_tpos: ort.InferenceSession | None = None
        self._active_providers: set[str] = set()
        self._ve_in = ""
        self._dec_ins: list[str] = []
        self._me_ins: list[str] = []
        self._ma_ins: list[str] = []
        self._pt_in = ""

        self._ensure_vision_loaded()
        if not load_memory_modules:
            self._ensure_decoder_loaded()

        self._pad_points = np.zeros((1, 1, 1, 2), dtype=np.float32)
        self._pad_labels = np.array([[[-1]]], dtype=np.int32)

    def _ensure_vision_loaded(self) -> None:
        if self._vision is not None:
            return
        self._vision = _open_session(self._paths["sam21_vision"], self._providers)
        self._active_providers |= set(self._vision.get_providers())
        self._ve_in = self._vision.get_inputs()[0].name

    def _release_vision(self) -> None:
        if self._vision is not None:
            self._vision = None
            gc.collect()

    def _ensure_decoder_loaded(self) -> None:
        if self._decoder is None:
            self._decoder = _open_session(self._paths["sam21_decoder"], self._providers)
            self._dec_ins = [i.name for i in self._decoder.get_inputs()]

    def _ensure_memory_loaded(self) -> None:
        self._ensure_decoder_loaded()
        if self._mem_enc is None:
            self._mem_enc = _open_session(self._paths["sam21_mem_enc"], self._providers)
            self._me_ins = [i.name for i in self._mem_enc.get_inputs()]
        if self._mem_attn is None:
            self._mem_attn = _open_session(self._paths["sam21_mem_attn"], self._providers)
            self._ma_ins = [i.name for i in self._mem_attn.get_inputs()]
        if self._ptr_tpos is None:
            self._ptr_tpos = _open_session(self._paths["sam21_ptr_tpos"], self._providers)
            self._pt_in = self._ptr_tpos.get_inputs()[0].name

    def _release_memory(self) -> None:
        changed = any(
            s is not None for s in (self._decoder, self._mem_enc, self._mem_attn, self._ptr_tpos)
        )
        self._decoder = None
        self._mem_enc = None
        self._mem_attn = None
        self._ptr_tpos = None
        if changed:
            gc.collect()

    @property
    def is_using_gpu(self) -> bool:
        return bool(self._active_providers & _GPU_PROVIDERS)

    def close(self) -> None:
        self._release_vision()
        self._release_memory()

    def __enter__(self) -> Sam21VideoSegmenter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def encode_frame(self, rgb: np.ndarray, *, compact_fp16: bool = False) -> FrameEmbedding:
        """Codifica un frame RGB `(H, W, 3)` una sola vez (reutilizable para múltiples clics/objetos)."""
        self._ensure_vision_loaded()
        assert self._vision is not None
        h, w = rgb.shape[:2]
        sz = self.image_size
        resized = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        normed = (resized - self._mean) / self._std
        tensor = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
        f0, f1, f2, f2_no_mem, vpos = self._vision.run(None, {self._ve_in: tensor})
        dt = np.float16 if compact_fp16 else np.float32
        return FrameEmbedding(
            feats0=np.asarray(f0, dtype=dt),
            feats1=np.asarray(f1, dtype=dt),
            feats2=np.asarray(f2, dtype=dt),
            feats2_no_mem=np.asarray(f2_no_mem, dtype=dt),
            vision_pos_embed=np.asarray(vpos, dtype=dt),
            width=w,
            height=h,
        )

    def _decode_raw(
        self,
        emb: FrameEmbedding,
        feats2_cond: np.ndarray,
        points: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Ejecuta `mask_decoder.onnx`; devuelve `(high_res_mask, iou, obj_score_logits, obj_ptr)`."""
        self._ensure_decoder_loaded()
        assert self._decoder is not None
        _, high_res, iou, obj_score, obj_ptr = self._decoder.run(
            None,
            {
                self._dec_ins[0]: np.asarray(emb.feats0, dtype=np.float32),
                self._dec_ins[1]: np.asarray(emb.feats1, dtype=np.float32),
                self._dec_ins[2]: np.asarray(feats2_cond, dtype=np.float32),
                self._dec_ins[3]: points,
                self._dec_ins[4]: labels,
            },
        )
        return (
            np.asarray(high_res, dtype=np.float32),
            float(np.asarray(iou).reshape(-1)[0]),
            np.asarray(obj_score, dtype=np.float32),
            np.asarray(obj_ptr, dtype=np.float32),
        )

    def _prompts_to_arrays(self, prompts: tuple[PointPrompt, ...] | list[PointPrompt]) -> tuple[np.ndarray, np.ndarray]:
        sz = float(self.image_size)
        coords = np.array([[[[p.x * sz, p.y * sz] for p in prompts]]], dtype=np.float32)
        labels = np.array([[[1 if p.positive else 0 for p in prompts]]], dtype=np.int32)
        return coords, labels

    def _high_res_to_binary(self, high_res: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
        logits = high_res[0, 0]
        if logits.shape != (out_h, out_w):
            logits = cv2.resize(logits, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return np.where(logits > 0.0, 255, 0).astype(np.uint8)

    def predict_mask_from_points(
        self,
        emb: FrameEmbedding,
        prompts: tuple[PointPrompt, ...] | list[PointPrompt],
        *,
        out_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Vista previa instantánea de máscara binaria `(H, W)` desde clics sobre un frame ya codificado."""
        out_w, out_h = out_size if out_size is not None else (emb.width, emb.height)
        if not prompts:
            return np.zeros((out_h, out_w), dtype=np.uint8), 0.0
        pts, lbs = self._prompts_to_arrays(prompts)
        high_res, iou, _, _ = self._decode_raw(emb, emb.feats2_no_mem, pts, lbs)
        return self._high_res_to_binary(high_res, out_w, out_h), iou

    def _encode_memory(
        self,
        emb: FrameEmbedding,
        high_res: np.ndarray,
        obj_score: np.ndarray,
        *,
        binarize: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._mem_enc is not None
        tokens, pos = self._mem_enc.run(
            None,
            {
                self._me_ins[0]: np.asarray(emb.feats2, dtype=np.float32),
                self._me_ins[1]: high_res,
                self._me_ins[2]: obj_score.reshape(1, 1).astype(np.float32),
                self._me_ins[3]: np.array(1.0 if binarize else 0.0, dtype=np.float32),
            },
        )
        return np.asarray(tokens, dtype=np.float32), np.asarray(pos, dtype=np.float32)

    def _init_memory(
        self, emb: FrameEmbedding, prompts: tuple[PointPrompt, ...]
    ) -> tuple[np.ndarray, float, _ObjectMemory]:
        pts, lbs = self._prompts_to_arrays(prompts)
        high_res, iou, obj_score, obj_ptr = self._decode_raw(emb, emb.feats2_no_mem, pts, lbs)
        cond_tokens, cond_pos = self._encode_memory(emb, high_res, obj_score, binarize=True)
        ptr_4 = obj_ptr.reshape(4, 1, 64).astype(np.float32)
        mask = self._high_res_to_binary(high_res, emb.width, emb.height)
        score = float(obj_score.reshape(-1)[0])
        mem = _ObjectMemory(
            cond_tokens=cond_tokens,
            cond_pos=cond_pos,
            cond_ptr=ptr_4,
        )
        return mask, max(0.0, iou if score > -10.0 else 0.0), mem

    def _step_memory(
        self,
        emb: FrameEmbedding,
        mem: _ObjectMemory,
        step_from_seed: int,
        total_steps: int,
    ) -> tuple[np.ndarray, float]:
        """Propaga la memoria temporal de un personaje al frame `emb` (paso `step_from_seed >= 1`)."""
        assert self._mem_attn is not None and self._ptr_tpos is not None
        # 1. Ensamblar los 7 bloques de memoria espacial (4096 tokens cada uno -> 28672 tokens):
        #    - Frame semilla (conditioning): fila temporal 6 (`tpos_enc[6]`)
        #    - Hasta 6 frames recientes (`offset = 1..6`): fila `offset - 1`
        #    - Relleno hasta 7 duplicando el bloque más reciente disponible.
        mem_tok_blocks: list[np.ndarray] = [mem.cond_tokens]
        mem_pos_blocks: list[np.ndarray] = [mem.cond_pos + self._tpos_enc[self.num_maskmem - 1]]

        recent_cap = self.num_maskmem - 1
        recent_slice = mem.recent_mem[-recent_cap:]
        # Ordenar de más reciente (`offset=1 -> row 0`) a más antiguo (`offset=k -> row k-1`).
        for offset_idx, (r_tok, r_pos) in enumerate(reversed(recent_slice)):
            mem_tok_blocks.append(r_tok)
            mem_pos_blocks.append(r_pos + self._tpos_enc[offset_idx])

        while len(mem_tok_blocks) < self.num_maskmem:
            mem_tok_blocks.append(mem_tok_blocks[-1])
            mem_pos_blocks.append(mem_pos_blocks[-1])

        # 2. Ensamblar los 16 punteros de objeto (4 tokens x 64 dims -> 64 tokens):
        denom = float(max(1, min(max(2, total_steps), self.max_pointers) - 1))
        ptr_blocks: list[np.ndarray] = [mem.cond_ptr]
        ptr_diffs: list[float] = [float(step_from_seed) / denom]

        for prev_step, prev_ptr in reversed(mem.recent_ptrs[-(self.max_pointers - 1) :]):
            ptr_blocks.append(prev_ptr)
            ptr_diffs.append(float(max(1, step_from_seed - prev_step)) / denom)

        while len(ptr_blocks) < self.max_pointers:
            ptr_blocks.append(ptr_blocks[-1])
            ptr_diffs.append(ptr_diffs[-1])

        diffs_arr = np.asarray(ptr_diffs[: self.max_pointers], dtype=np.float32)
        ptr_pos_16 = np.asarray(
            self._ptr_tpos.run(None, {self._pt_in: diffs_arr})[0], dtype=np.float32
        )
        ptr_pos_64 = np.repeat(ptr_pos_16, 4, axis=0).reshape(self.max_pointers * 4, 1, 64)

        memory = np.concatenate(mem_tok_blocks + ptr_blocks[: self.max_pointers], axis=0)
        memory_pos = np.concatenate(mem_pos_blocks + [ptr_pos_64], axis=0)

        cur_feat = np.asarray(emb.feats2, dtype=np.float32).reshape(1, 256, 4096).transpose(2, 0, 1)
        cur_pos = np.asarray(emb.vision_pos_embed, dtype=np.float32).reshape(1, 256, 4096).transpose(2, 0, 1)

        try:
            cond_feats = np.asarray(
                self._mem_attn.run(
                    None,
                    {
                        self._ma_ins[0]: cur_feat,
                        self._ma_ins[1]: cur_pos,
                        self._ma_ins[2]: memory,
                        self._ma_ins[3]: memory_pos,
                    },
                )[0],
                dtype=np.float32,
            )
        except Exception as exc:
            # Si la GPU de 4 GB está casi llena por otras apps (p. ej. OBS/navegador), bajar solo
            # `memory_attention` a CPU en lugar de abortar todo el plano.
            if "Allocate" in str(exc) or "memory" in str(exc).lower():
                self._mem_attn = None
                gc.collect()
                self._mem_attn = _open_session(self._paths["sam21_mem_attn"], ["CPUExecutionProvider"])
                self._ma_ins = [i.name for i in self._mem_attn.get_inputs()]
                cond_feats = np.asarray(
                    self._mem_attn.run(
                        None,
                        {
                            self._ma_ins[0]: cur_feat,
                            self._ma_ins[1]: cur_pos,
                            self._ma_ins[2]: memory,
                            self._ma_ins[3]: memory_pos,
                        },
                    )[0],
                    dtype=np.float32,
                )
            else:
                raise

        high_res, iou, obj_score, obj_ptr = self._decode_raw(
            emb, cond_feats, self._pad_points, self._pad_labels
        )
        tok, pos = self._encode_memory(emb, high_res, obj_score, binarize=False)
        mem.recent_mem.append((tok, pos))
        if len(mem.recent_mem) > recent_cap:
            mem.recent_mem.pop(0)
        mem.recent_ptrs.append((step_from_seed, obj_ptr.reshape(4, 1, 64).astype(np.float32)))
        if len(mem.recent_ptrs) > self.max_pointers:
            mem.recent_ptrs.pop(0)

        score = float(obj_score.reshape(-1)[0])
        if score <= 0.0:
            return np.zeros((emb.height, emb.width), dtype=np.uint8), 0.0
        return self._high_res_to_binary(high_res, emb.width, emb.height), max(0.0, iou)

    def track_shot(
        self,
        video_path: Path,
        shot: Shot,
        targets: list[TargetSpec],
        out_dir: Path,
        *,
        stride: int = 0,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[int, Path]:
        """Propaga máscaras binarias para uno o varios personajes en `shot` y las guarda en `.npz`."""
        active = [t for t in targets if t.prompts]
        if not active or shot.frame_count <= 0:
            return {}

        out_dir.mkdir(parents=True, exist_ok=True)
        n = shot.frame_count
        eff_stride = int(stride) if int(stride) > 0 else (1 if self.is_using_gpu else 6)

        # Resolver frame inicial local de cada objetivo y el conjunto común de keyframes.
        init_by_tid: dict[int, int] = {}
        keyframe_set: set[int] = set(range(0, n, eff_stride))
        keyframe_set.add(n - 1)
        for tgt in active:
            raw_init = 0 if tgt.init_frame is None else int(tgt.init_frame) - shot.start_frame
            loc = int(np.clip(raw_init, 0, n - 1))
            init_by_tid[tgt.target_id] = loc
            keyframe_set.add(loc)
        keyframes = sorted(keyframe_set)

        # Fase 1: liberar memoria temporal y cargar SOLO `vision_encoder` para codificar keyframes
        # en fp16 compacto (mantiene el pico de VRAM <= 1.8 GB en GPUs de 4 GB).
        self._release_memory()
        self._ensure_vision_loaded()

        embeddings: dict[int, FrameEmbedding] = {}
        grays_small: list[np.ndarray] = []
        width, height = 0, 0
        kf_lookup = set(keyframes)
        total_work = len(keyframes) * (1 + len(active))
        done_work = 0

        with VideoFrameReader(video_path) as reader:
            for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
                local_i = frame_idx - shot.start_frame
                if local_i < 0 or local_i >= n:
                    continue
                if width == 0:
                    height, width = rgb.shape[:2]
                if eff_stride > 1:
                    flow_w = min(width, _FLOW_MAX_W)
                    flow_h = max(16, int(round(height * (flow_w / max(1, width)))))
                    gray = cv2.cvtColor(
                        cv2.resize(rgb, (flow_w, flow_h), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_RGB2GRAY,
                    )
                    grays_small.append(gray)
                if local_i in kf_lookup:
                    embeddings[local_i] = self.encode_frame(rgb, compact_fp16=True)
                    done_work += 1
                    if on_progress is not None:
                        on_progress(done_work, total_work)

        if width == 0 or height == 0:
            return {}

        # Fase 2: descargar `vision_encoder` de VRAM antes de cargar `memory_attention` + decoder.
        self._release_vision()
        self._ensure_memory_loaded()

        results: dict[int, Path] = {}
        for tgt in active:
            masks = np.zeros((n, height, width), dtype=np.uint8)
            scores = np.zeros((n,), dtype=np.float32)
            seed_i = init_by_tid[tgt.target_id]
            seed_emb = embeddings[seed_i]

            # 1. Semilla en `seed_i` (clics del usuario).
            seed_mask, seed_score, fwd_mem = self._init_memory(seed_emb, tgt.prompts)
            masks[seed_i] = seed_mask
            scores[seed_i] = seed_score
            done_work += 1
            if on_progress is not None:
                on_progress(done_work, total_work)

            # 2. Propagación hacia delante (`seed_i -> fin`).
            fwd_kfs = [k for k in keyframes if k > seed_i]
            for step_idx, k in enumerate(fwd_kfs, start=1):
                m, sc = self._step_memory(embeddings[k], fwd_mem, step_idx, len(fwd_kfs) + 1)
                masks[k] = m
                scores[k] = sc
                done_work += 1
                if on_progress is not None:
                    on_progress(done_work, total_work)

            # 3. Propagación hacia atrás (`seed_i -> inicio`) con copia limpia de memoria semilla.
            bwd_kfs = [k for k in reversed(keyframes) if k < seed_i]
            if bwd_kfs:
                bwd_mem = _ObjectMemory(
                    cond_tokens=fwd_mem.cond_tokens,
                    cond_pos=fwd_mem.cond_pos,
                    cond_ptr=fwd_mem.cond_ptr,
                )
                for step_idx, k in enumerate(bwd_kfs, start=1):
                    m, sc = self._step_memory(embeddings[k], bwd_mem, step_idx, len(bwd_kfs) + 1)
                    masks[k] = m
                    scores[k] = sc
                    done_work += 1
                    if on_progress is not None:
                        on_progress(done_work, total_work)

            # 4. Si se usó `stride > 1`, interpolar frames intermedios con flujo óptico bidireccional.
            if eff_stride > 1 and len(grays_small) == n:
                _fill_masks_optical_flow(grays_small, masks, scores, keyframes)

            dst = out_dir / f"shot_{shot.index:03d}_target_{tgt.target_id:02d}.npz"
            np.savez_compressed(
                dst,
                masks=masks,
                scores=scores,
                init_frame=np.int32(shot.start_frame + seed_i),
                prompts_sig=np.array(prompts_signature(tgt, shot)),
            )
            results[tgt.target_id] = dst

        return results
