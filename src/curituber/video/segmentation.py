"""Segmentación y seguimiento multi-personaje en video con SAM 2.1 Hiera-Tiny (100 % ONNX).

Ejecuta el pipeline completo de memoria temporal de SAM 2.1 (`vision_encoder`, `mask_decoder`,
`memory_encoder`, `memory_attention` y `pointer_tpos`) compartiendo el encoder visual entre todos
los personajes del mismo plano. Soporta propagación bidireccional desde cualquier frame inicial
y relleno denso por flujo óptico cuando se usa `stride > 1` en CPU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import gc
import json
import os
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from curituber.assets.models import MODEL_SPECS, SAM21_MODEL_KEYS, get_models_dir
from curituber.avatar.onnx_runner import _select_providers
from curituber.video.contracts import (
    PointPrompt,
    Shot,
    TargetSpec,
    mask_signature,
    prompts_signature,
)
from curituber.video.io import VideoFrameReader
from curituber.video.masks import PackedMaskSequence, save_mask_npz

__all__ = [
    "FrameEmbedding",
    "Sam21VideoSegmenter",
    "prompts_signature",
    "resolve_sam21_paths",
    "sam21_models_present",
]

_GPU_PROVIDERS = frozenset({"CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"})
_FLOW_MAX_W = 320
# Bytes en RAM de un keyframe durante el seguimiento (feats0 + feats1 + feats2 en fp16; el
# `vision_pos_embed` es igual en todos los frames y se guarda una sola vez).
_BYTES_PER_KEYFRAME = (32 * 256 * 256 + 64 * 128 * 128 + 256 * 64 * 64) * 2
_RAM_FRACTION_FOR_KEYFRAMES = 0.35


@dataclass(frozen=True)
class FrameEmbedding:
    """Salida reutilizable de `vision_encoder.onnx` para un frame (compartida entre personajes)."""

    feats0: np.ndarray  # (1, 32, 256, 256)
    feats1: np.ndarray  # (1, 64, 128, 128)
    feats2: np.ndarray  # (1, 256, 64, 64)
    feats2_no_mem: np.ndarray | None  # (1, 256, 64, 64); None si solo se usa para propagar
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
    # En CUDA, `memory_attention` avisa en cada paso de que ScatterND sin reducción solo es exacto
    # sin índices repetidos (aquí no los hay): ese aviso sale por el registro global, no la sesión.
    ort.set_default_logger_severity(3)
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


class _MaskFrames(Protocol):
    """Secuencia de máscaras indexable por frame (`np.ndarray (N, H, W)` o `PackedMaskSequence`)."""

    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> np.ndarray: ...

    def __setitem__(self, idx: int, value: np.ndarray) -> None: ...


def _fill_masks_optical_flow(
    grays_small: list[np.ndarray],
    masks: _MaskFrames,
    scores: np.ndarray,
    keyframes: list[int],
) -> None:
    """Interpola máscaras entre keyframes SAM 2.1 usando flujo óptico bidireccional (cero escalones).

    Funciona frame a frame, así que acepta tanto un array `(N, H, W)` como una secuencia
    empaquetada a 1 bit (`PackedMaskSequence`) sin desempaquetar el plano entero.
    """
    n = len(masks)
    if len(keyframes) < 2:
        if len(keyframes) == 1:
            k0 = keyframes[0]
            m0 = np.array(masks[k0], copy=True)
            for i in range(n):
                masks[i] = m0
            scores[:] = scores[k0]
        return

    kf = sorted(set(keyframes))
    if kf[0] > 0:
        m_first = np.array(masks[kf[0]], copy=True)
        for i in range(kf[0]):
            masks[i] = m_first
        scores[: kf[0]] = scores[kf[0]]
    if kf[-1] < n - 1:
        m_last = np.array(masks[kf[-1]], copy=True)
        for i in range(kf[-1] + 1, n):
            masks[i] = m_last
        scores[kf[-1] + 1 :] = scores[kf[-1]]

    for a, b in zip(kf[:-1], kf[1:], strict=False):
        gap = b - a
        if gap <= 1:
            continue
        ma = (masks[a] > 0).astype(np.float32)
        mb = (masks[b] > 0).astype(np.float32)
        if not np.any(ma) and not np.any(mb):
            zeros = np.zeros(ma.shape, dtype=np.uint8)
            for f in range(a + 1, b):
                masks[f] = zeros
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


def keyframe_ram_budget() -> int:
    """Cuántos embeddings de SAM 2.1 caben en RAM a la vez (35 % de la RAM libre, mínimo 24).

    `CURITUBER_SAM_MAX_KEYFRAMES` lo fija a mano (útil en pruebas para forzar el modo por bloques).
    """
    env = os.environ.get("CURITUBER_SAM_MAX_KEYFRAMES", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    try:
        import psutil

        avail = int(psutil.virtual_memory().available)
    except Exception:
        avail = 4 * 1024**3
    return max(24, int(avail * _RAM_FRACTION_FOR_KEYFRAMES / _BYTES_PER_KEYFRAME))


@dataclass
class _TargetPlan:
    """Orden de pasos de propagación de un personaje (idéntico se procese o no por bloques)."""

    seed: int
    fwd_step: dict[int, int]  # keyframe -> índice de paso hacia delante (1..)
    fwd_total: int
    bwd_step: dict[int, int]  # keyframe -> índice de paso hacia atrás (1..)
    bwd_total: int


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

    def encode_frame(
        self, rgb: np.ndarray, *, compact_fp16: bool = False, keep_no_mem: bool = True
    ) -> FrameEmbedding:
        """Codifica un frame RGB `(H, W, 3)` una sola vez (reutilizable para múltiples clics/objetos).

        `keep_no_mem=False` descarta `feats2_no_mem` (solo lo usan los frames con clics) para
        ahorrar 2 MB de RAM por keyframe durante la propagación.
        """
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
            feats2_no_mem=np.asarray(f2_no_mem, dtype=dt) if keep_no_mem else None,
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
        if emb.feats2_no_mem is None:
            raise ValueError("Este embedding se codificó sin `feats2_no_mem` (keep_no_mem=False).")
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
        if emb.feats2_no_mem is None:
            raise ValueError("El frame semilla necesita `feats2_no_mem` (keep_no_mem=True).")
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

    def _vision_phase(self) -> None:
        """Deja en VRAM solo `vision_encoder` (libera decoder + memoria si estaban cargados)."""
        self._release_memory()
        self._ensure_vision_loaded()

    def _memory_phase(self) -> None:
        """Deja en VRAM solo decoder + memoria (libera `vision_encoder`)."""
        self._release_vision()
        self._ensure_memory_loaded()

    def track_shot(
        self,
        video_path: Path,
        shot: Shot,
        targets: list[TargetSpec],
        out_dir: Path,
        *,
        stride: int = 0,
        on_progress: Callable[[int, int], None] | None = None,
        max_keyframes_in_ram: int | None = None,
    ) -> dict[int, Path]:
        """Propaga máscaras binarias para uno o varios personajes en `shot` y las guarda en `.npz`.

        Si todos los keyframes caben en RAM se codifican de una pasada (como siempre). Si no
        (planos largos, sobre todo con `stride=1` en GPU), recorre el plano por bloques de
        `max_keyframes_in_ram`: codificar bloque -> propagar bloque. Cada personaje hace
        exactamente los mismos pasos en el mismo orden, así que las máscaras salen idénticas y
        el pico de RAM queda acotado (~8 MB por keyframe del bloque).
        """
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
        kf_lookup = set(keyframes)
        seeds = set(init_by_tid.values())
        min_seed, max_seed = min(seeds), max(seeds)

        plans: dict[int, _TargetPlan] = {}
        for tgt in active:
            seed = init_by_tid[tgt.target_id]
            fwd = [k for k in keyframes if k > seed]
            bwd = [k for k in reversed(keyframes) if k < seed]
            plans[tgt.target_id] = _TargetPlan(
                seed=seed,
                fwd_step={k: i for i, k in enumerate(fwd, start=1)},
                fwd_total=len(fwd) + 1,
                bwd_step={k: i for i, k in enumerate(bwd, start=1)},
                bwd_total=len(bwd) + 1,
            )

        budget = max(1, int(max_keyframes_in_ram) if max_keyframes_in_ram else keyframe_ram_budget())
        single_pass = len(keyframes) <= budget
        # En modo por bloques: la pasada hacia delante solo necesita keyframes >= primera semilla
        # y la pasada hacia atrás (descendente) los < última semilla.
        bwd_needed_desc = [k for k in reversed(keyframes) if k < max_seed]
        n_encodes = (
            len(keyframes)
            if single_pass
            else sum(1 for k in keyframes if k >= min_seed) + len(bwd_needed_desc)
        )
        total_work = n_encodes + len(keyframes) * len(active)
        work = [0]

        def _tick() -> None:
            work[0] += 1
            if on_progress is not None:
                on_progress(work[0], total_work)

        masks: dict[int, PackedMaskSequence] = {}
        scores: dict[int, np.ndarray] = {}
        fwd_mem: dict[int, _ObjectMemory] = {}
        bwd_mem: dict[int, _ObjectMemory] = {}
        shared_vpos: list[np.ndarray] = []
        store: dict[int, FrameEmbedding] = {}

        def _encode_into(local_i: int, rgb: np.ndarray) -> None:
            self._vision_phase()
            emb = self.encode_frame(rgb, compact_fp16=True, keep_no_mem=local_i in seeds)
            # El `vision_pos_embed` es igual en todos los frames: compartir un único array.
            if not shared_vpos:
                shared_vpos.append(emb.vision_pos_embed)
            elif np.array_equal(emb.vision_pos_embed, shared_vpos[0]):
                emb = replace(emb, vision_pos_embed=shared_vpos[0])
            store[local_i] = emb
            _tick()

        def _run_forward() -> None:
            """Semillas + pasos hacia delante de todos los personajes sobre `store` (ascendente)."""
            if not store:
                return
            self._memory_phase()
            order = sorted(store)
            for tgt in active:
                tid = tgt.target_id
                plan = plans[tid]
                for k in order:
                    if k < plan.seed:
                        continue
                    emb = store[k]
                    if k == plan.seed:
                        m, sc, mem = self._init_memory(emb, tgt.prompts)
                        masks[tid][k] = m
                        scores[tid][k] = sc
                        fwd_mem[tid] = mem
                    elif tid in fwd_mem:
                        m, sc = self._step_memory(emb, fwd_mem[tid], plan.fwd_step[k], plan.fwd_total)
                        masks[tid][k] = m
                        scores[tid][k] = sc
                    _tick()

        def _run_backward() -> None:
            """Pasos hacia atrás desde la semilla con copia limpia de su memoria (descendente)."""
            if not store:
                return
            self._memory_phase()
            order = sorted(store, reverse=True)
            for tgt in active:
                tid = tgt.target_id
                plan = plans[tid]
                for k in order:
                    if k >= plan.seed:
                        continue
                    if tid in fwd_mem:
                        if tid not in bwd_mem:
                            src = fwd_mem[tid]
                            bwd_mem[tid] = _ObjectMemory(
                                cond_tokens=src.cond_tokens,
                                cond_pos=src.cond_pos,
                                cond_ptr=src.cond_ptr,
                            )
                        m, sc = self._step_memory(
                            store[k], bwd_mem[tid], plan.bwd_step[k], plan.bwd_total
                        )
                        masks[tid][k] = m
                        scores[tid][k] = sc
                    _tick()

        # Fase 1: decodificar el plano una vez; codificar keyframes (en bloques si no caben).
        grays_small: list[np.ndarray] = []
        width, height = 0, 0
        with VideoFrameReader(video_path) as reader:
            for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
                local_i = frame_idx - shot.start_frame
                if local_i < 0 or local_i >= n:
                    continue
                if width == 0:
                    height, width = rgb.shape[:2]
                    for tgt in active:
                        masks[tgt.target_id] = PackedMaskSequence(n, height, width)
                        scores[tgt.target_id] = np.zeros((n,), dtype=np.float32)
                if eff_stride > 1:
                    flow_w = min(width, _FLOW_MAX_W)
                    flow_h = max(16, int(round(height * (flow_w / max(1, width)))))
                    gray = cv2.cvtColor(
                        cv2.resize(rgb, (flow_w, flow_h), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_RGB2GRAY,
                    )
                    grays_small.append(gray)
                if local_i not in kf_lookup:
                    continue
                if single_pass:
                    _encode_into(local_i, rgb)
                elif local_i >= min_seed:
                    _encode_into(local_i, rgb)
                    if len(store) >= budget:
                        _run_forward()
                        store.clear()

        if width == 0 or height == 0:
            return {}

        # Fase 2: propagar memoria temporal (vision_encoder fuera de VRAM).
        if single_pass:
            _run_forward()
            _run_backward()
            store.clear()
        else:
            _run_forward()
            store.clear()
            # Pasada hacia atrás por bloques descendentes: se vuelve a decodificar desde el inicio
            # del plano (mismo punto de entrada que la primera pasada, sin saltos intermedios).
            for b0 in range(0, len(bwd_needed_desc), budget):
                block = bwd_needed_desc[b0 : b0 + budget]
                block_set = set(block)
                hi = max(block)
                with VideoFrameReader(video_path) as reader:
                    for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.start_frame + hi + 1):
                        local_i = frame_idx - shot.start_frame
                        if local_i in block_set:
                            _encode_into(local_i, rgb)
                _run_backward()
                store.clear()

        # Fase 3: interpolar frames intermedios con flujo óptico y guardar (1 bit por píxel).
        results: dict[int, Path] = {}
        for tgt in active:
            tid = tgt.target_id
            if eff_stride > 1 and len(grays_small) == n:
                _fill_masks_optical_flow(grays_small, masks[tid], scores[tid], keyframes)
            psig = prompts_signature(tgt, shot)
            dst = out_dir / f"shot_{shot.index:03d}_target_{tid:02d}.npz"
            save_mask_npz(
                dst,
                masks[tid],
                scores=scores[tid],
                init_frame=np.int32(shot.start_frame + init_by_tid[tid]),
                prompts_sig=np.array(psig),
                stride=np.int32(eff_stride),
                mask_sig=np.array(mask_signature(psig, eff_stride)),
            )
            results[tid] = dst
        return results
