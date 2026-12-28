"""Borrado de personajes manteniendo el fondo (híbrido placa temporal + LaMa FP32 ONNX).

Estrategia en dos modos automáticos por plano (100 % ONNX Runtime, sin PyTorch):
  1. Cámara fija o casi fija: construye una placa limpia mediante mediana temporal de los píxeles
     no cubiertos del plano (recupera el fondo real sin parpadeo) y usa `lama_fp32.onnx` una sola
     vez solo sobre huecos que estuvieron tapados el 100 % del plano.
  2. Cámara en movimiento: intenta prestar píxeles reales de frames vecinos alineados por
     homografía RANSAC fuera de la máscara, rellena el hueco restante con `lama_fp32.onnx` sobre
     un recorte `512×512` con contexto y propaga suavemente entre keyframes con flujo óptico.

Solo borra los personajes en modo `body`; los objetivos en modo `head` dejan intacto el original.
"""

from __future__ import annotations

from collections.abc import Callable
import gc
from pathlib import Path
import warnings

import cv2
import numpy as np
import onnxruntime as ort

from curituber.avatar.onnx_runner import _select_providers
from curituber.video.contracts import Shot
from curituber.video.io import FfmpegVideoWriter, VideoFrameReader
from curituber.video.masks import PackedMaskSequence, load_mask_sequence

_GPU_PROVIDERS = frozenset({"CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"})
_LAMA_SIZE = 512
_FLOW_MAX_W = 320


def dilate_inpaint_masks(
    masks: np.ndarray | PackedMaskSequence, *, height: int
) -> np.ndarray | PackedMaskSequence:
    """Dilata máscaras binarias `(N, H, W)` ~2.2 % de altura (`8..18 px`) para eliminar halos.

    Con una `PackedMaskSequence` dilata frame a frame y devuelve otra secuencia empaquetada
    (la dilatación de una máscara `0/255` sigue siendo `0/255`, así que no se pierde nada).
    """
    radius = max(8, min(18, int(round(height * 0.022))))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if isinstance(masks, PackedMaskSequence):
        packed_out = PackedMaskSequence(*masks.shape)
        for i in range(len(masks)):
            if masks.frame_any(i):
                packed_out[i] = cv2.dilate(masks[i], kernel)
        return packed_out
    out = np.empty_like(masks, dtype=np.uint8)
    for i in range(masks.shape[0]):
        m = masks[i]
        if np.any(m):
            out[i] = cv2.dilate(np.where(m > 0, 255, 0).astype(np.uint8), kernel)
        else:
            out[i] = 0
    return out


def merge_union_masks(mask_paths: list[Path], expected_frames: int) -> PackedMaskSequence | None:
    """Une múltiples archivos `.npz` de máscaras en una sola secuencia binaria `(N, H, W)`.

    Trabaja a 1 bit por píxel: un plano largo a 1080p ya no necesita varios GB de RAM.
    """
    union: PackedMaskSequence | None = None
    for path in mask_paths:
        m = load_mask_sequence(path)
        if m is None or len(m) == 0:
            continue
        take = min(expected_frames, len(m))
        if union is None:
            union = PackedMaskSequence(expected_frames, m.height, m.width)
        if (m.height, m.width) != (union.height, union.width):
            for i in range(take):
                resized = cv2.resize(m[i], (union.width, union.height), interpolation=cv2.INTER_NEAREST)
                union[i] = np.maximum(union[i], resized)
        else:
            np.bitwise_or(union.packed[:take], m.packed[:take], out=union.packed[:take])
    return union


def _soft_blend_into_frame(
    orig_rgb: np.ndarray,
    fill_rgb: np.ndarray,
    dilated_mask: np.ndarray,
    *,
    feather_sigma: float = 2.4,
) -> np.ndarray:
    """Mezcla `fill_rgb` dentro de `orig_rgb` solo en `dilated_mask` con borde suavizado."""
    if not np.any(dilated_mask):
        return orig_rgb.copy()
    raw = (dilated_mask > 0).astype(np.float32)
    alpha = cv2.GaussianBlur(raw, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
    # Mantener opaco el núcleo interior mientras los 4-5 px exteriores se funden suavemente.
    alpha = np.clip(alpha * 1.18, 0.0, 1.0)[:, :, None]
    blended = fill_rgb.astype(np.float32) * alpha + orig_rgb.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _match_background_exposure(
    frame_rgb: np.ndarray, plate_rgb: np.ndarray, dilated_mask: np.ndarray
) -> np.ndarray:
    """Compensa ligeras variaciones de auto-exposición entre el frame actual y la placa limpia."""
    bg = dilated_mask == 0
    if int(bg.sum()) < 256:
        return plate_rgb
    f_mean = frame_rgb[bg].mean(axis=0, dtype=np.float32)
    p_mean = plate_rgb[bg].mean(axis=0, dtype=np.float32)
    gain = np.clip(f_mean / np.maximum(p_mean, 8.0), 0.82, 1.22)
    if float(np.max(np.abs(gain - 1.0))) < 0.015:
        return plate_rgb
    return np.clip(plate_rgb.astype(np.float32) * gain[None, None, :], 0.0, 255.0).astype(np.uint8)


def _estimate_bg_homography(
    src_gray: np.ndarray,
    dst_gray: np.ndarray,
    src_mask: np.ndarray,
    dst_mask: np.ndarray,
) -> np.ndarray | None:
    """Estima homografía `src -> dst` usando exclusivamente puntos de fondo fuera de las máscaras."""
    valid_src = (src_mask == 0).astype(np.uint8) * 255
    pts_src = cv2.goodFeaturesToTrack(
        src_gray, maxCorners=220, qualityLevel=0.015, minDistance=12, mask=valid_src
    )
    if pts_src is None or len(pts_src) < 16:
        return None
    pts_dst, status, _ = cv2.calcOpticalFlowPyrLK(
        src_gray, dst_gray, pts_src, None, winSize=(21, 21), maxLevel=3
    )
    if pts_dst is None or status is None:
        return None

    h, w = dst_gray.shape[:2]
    ok_src: list[np.ndarray] = []
    ok_dst: list[np.ndarray] = []
    for p0, p1, st in zip(pts_src[:, 0], pts_dst[:, 0], status[:, 0], strict=False):
        if st != 1:
            continue
        x1, y1 = int(round(float(p1[0]))), int(round(float(p1[1])))
        if 0 <= x1 < w and 0 <= y1 < h and dst_mask[y1, x1] == 0:
            ok_src.append(p0)
            ok_dst.append(p1)
    if len(ok_src) < 14:
        return None

    h_mat, inliers = cv2.findHomography(
        np.asarray(ok_src, dtype=np.float32),
        np.asarray(ok_dst, dtype=np.float32),
        cv2.RANSAC,
        3.0,
    )
    if h_mat is None or inliers is None or int(inliers.sum()) < 14:
        return None
    # Descartar homografías degeneradas (escala extrema o inversión).
    det = float(np.linalg.det(h_mat[:2, :2]))
    if not (0.55 <= det <= 1.80):
        return None
    return h_mat.astype(np.float32)


def detect_static_camera(
    frames_small: list[np.ndarray], masks_small: list[np.ndarray]
) -> bool:
    """True si el fondo fuera de la máscara permanece estático (trípode o cámara fija con ligero pulso)."""
    if len(frames_small) < 2:
        return True
    pair_disps: list[float] = []
    for a_rgb, b_rgb, a_m, b_m in zip(
        frames_small[:-1], frames_small[1:], masks_small[:-1], masks_small[1:], strict=False
    ):
        ga = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY)
        bg_a = (a_m == 0).astype(np.uint8) * 255
        pts = cv2.goodFeaturesToTrack(ga, maxCorners=150, qualityLevel=0.02, minDistance=10, mask=bg_a)
        if pts is None or len(pts) < 10:
            continue
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts, None, winSize=(17, 17), maxLevel=3)
        if nxt is None or st is None:
            continue
        h, w = gb.shape[:2]
        dists: list[float] = []
        for p0, p1, s in zip(pts[:, 0], nxt[:, 0], st[:, 0], strict=False):
            if s != 1:
                continue
            x1, y1 = int(round(float(p1[0]))), int(round(float(p1[1])))
            if 0 <= x1 < w and 0 <= y1 < h and b_m[y1, x1] == 0:
                dists.append(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
        if len(dists) >= 8:
            pair_disps.append(float(np.median(dists)))

    if not pair_disps:
        return False
    # Usar mediana + tope robusto para tolerar sombras en movimiento o vibración leve de trípode
    # sin confundirlo con paneos reales (que mueven decenas de píxeles).
    if float(np.median(pair_disps)) >= 2.0 or max(pair_disps) >= 6.0:
        return False

    # Comprobar también deriva acumulada entre el primer y el último frame muestreado.
    g0 = cv2.cvtColor(frames_small[0], cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(frames_small[-1], cv2.COLOR_RGB2GRAY)
    bg0 = (masks_small[0] == 0).astype(np.uint8) * 255
    pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=150, qualityLevel=0.02, minDistance=10, mask=bg0)
    if pts0 is not None and len(pts0) >= 10:
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, winSize=(21, 21), maxLevel=3)
        if pts1 is not None and st1 is not None:
            h, w = g1.shape[:2]
            end_dists = [
                float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                for p0, p1, s in zip(pts0[:, 0], pts1[:, 0], st1[:, 0], strict=False)
                if s == 1
                and 0 <= int(round(float(p1[0]))) < w
                and 0 <= int(round(float(p1[1]))) < h
                and masks_small[-1][int(round(float(p1[1]))), int(round(float(p1[0])))] == 0
            ]
            if len(end_dists) >= 8 and float(np.median(end_dists)) >= 8.0:
                return False
    return True


def build_temporal_median_plate(
    frames: list[np.ndarray], dilated_masks: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Construye placa de fondo por mediana temporal en píxeles no tapados + mapa de huecos."""
    h, w = frames[0].shape[:2]
    stack = np.stack(frames, axis=0).astype(np.float32)  # (S, H, W, 3)
    m_stack = np.stack([m > 0 for m in dilated_masks], axis=0)  # (S, H, W)
    valid_count = (~m_stack).sum(axis=0)
    stack[m_stack] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)

    min_obs = 2 if len(frames) >= 10 else 1
    hole = (valid_count < min_obs) | np.isnan(med[:, :, 0])
    plate = np.where(hole[:, :, None], 0.0, np.nan_to_num(med, nan=0.0))
    plate_u8 = np.clip(plate, 0.0, 255.0).astype(np.uint8)
    hole_u8 = np.where(hole, 255, 0).astype(np.uint8)
    if np.any(hole):
        # Inicialización Telea solo para dar bordes limpios antes de LaMa (sin ceros negros).
        plate_u8 = cv2.inpaint(plate_u8, hole_u8, 5, cv2.INPAINT_TELEA)
    return plate_u8, hole_u8


class LamaInpainterSession:
    """Sesión ONNX Runtime para `lama_fp32.onnx` (512×512) con recorte contextual."""

    def __init__(self, model_path: Path, *, prefer_gpu: bool = True) -> None:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        providers = _select_providers(prefer_gpu)
        try:
            self._session: ort.InferenceSession | None = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=providers
            )
        except Exception:
            if providers == ["CPUExecutionProvider"]:
                raise
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        self._active_providers = set(self._session.get_providers())
        ins = self._session.get_inputs()
        self._img_name = ins[0].name
        self._mask_name = ins[1].name

    @property
    def is_using_gpu(self) -> bool:
        return bool(self._active_providers & _GPU_PROVIDERS)

    def close(self) -> None:
        if self._session is not None:
            self._session = None
            gc.collect()

    def __enter__(self) -> LamaInpainterSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def inpaint_crop(
        self, rgb: np.ndarray, mask_u8: np.ndarray, *, pad_factor: float = 1.65
    ) -> np.ndarray:
        """Rellena `mask_u8 > 0` usando un recorte cuadrado con contexto reescalado a 512×512."""
        if self._session is None:
            raise RuntimeError("LamaInpainterSession ya cerrada")
        ys, xs = np.where(mask_u8 > 0)
        if xs.size < 16:
            return rgb.copy()

        h, w = rgb.shape[:2]
        mx0, mx1 = int(xs.min()), int(xs.max()) + 1
        my0, my1 = int(ys.min()), int(ys.max()) + 1
        mw, mh = mx1 - mx0, my1 - my0
        side = max(256, int(round(max(mw, mh) * pad_factor)))
        if side >= int(0.85 * max(w, h)):
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            cx, cy = 0.5 * (mx0 + mx1), 0.5 * (my0 + my1)
            half = side // 2
            x0 = max(0, min(w - side, int(round(cx)) - half))
            y0 = max(0, min(h - side, int(round(cy)) - half))
            x1 = min(w, x0 + side)
            y1 = min(h, y0 + side)

        crop_rgb = rgb[y0:y1, x0:x1]
        crop_mask = mask_u8[y0:y1, x0:x1]
        ch, cw = crop_rgb.shape[:2]

        img_512 = cv2.resize(crop_rgb, (_LAMA_SIZE, _LAMA_SIZE), interpolation=cv2.INTER_AREA)
        msk_512 = cv2.resize(crop_mask, (_LAMA_SIZE, _LAMA_SIZE), interpolation=cv2.INTER_NEAREST)
        img_t = np.transpose(img_512.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        msk_t = (msk_512 > 127).astype(np.float32)[None, None, :, :]

        out = self._session.run(None, {self._img_name: img_t, self._mask_name: msk_t})[0]
        pred = np.asarray(out[0], dtype=np.float32).transpose(1, 2, 0)
        if float(pred.max()) <= 1.5:
            pred *= 255.0
        pred_u8 = np.clip(pred, 0.0, 255.0).astype(np.uint8)
        pred_crop = cv2.resize(
            pred_u8,
            (cw, ch),
            interpolation=cv2.INTER_CUBIC if (cw > _LAMA_SIZE or ch > _LAMA_SIZE) else cv2.INTER_AREA,
        )

        blended_crop = _soft_blend_into_frame(crop_rgb, pred_crop, crop_mask)
        result = rgb.copy()
        result[y0:y1, x0:x1] = blended_crop
        return result


def _warp_rgb_with_flow(img_rgb: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Deforma un frame RGB `(H, W, 3)` usando flujo óptico `(fh, fw, 2)` en resolución reducida."""
    h, w = img_rgb.shape[:2]
    fh, fw = flow.shape[:2]
    if (fw, fh) != (w, h):
        fx = cv2.resize(flow[:, :, 0], (w, h), interpolation=cv2.INTER_LINEAR) * (w / float(fw))
        fy = cv2.resize(flow[:, :, 1], (w, h), interpolation=cv2.INTER_LINEAR) * (h / float(fh))
    else:
        fx, fy = flow[:, :, 0], flow[:, :, 1]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        img_rgb,
        grid_x + fx,
        grid_y + fy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _inpaint_static_shot(
    video_path: Path,
    shot: Shot,
    dilated_masks: np.ndarray | PackedMaskSequence,
    fps: float,
    lama: LamaInpainterSession,
    out_video: Path,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Modo rápido de cámara fija: placa por mediana temporal alineada + 1 pasada LaMa en huecos."""
    n, h, w = dilated_masks.shape
    sample_step = max(1, n // 36)
    sample_indices = set(range(0, n, sample_step))
    sample_indices.add(n - 1)
    sampled_frames: list[np.ndarray] = []
    sampled_masks: list[np.ndarray] = []

    with VideoFrameReader(video_path) as reader:
        for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
            loc = frame_idx - shot.start_frame
            if loc in sample_indices and 0 <= loc < n:
                sampled_frames.append(rgb.copy())
                sampled_masks.append(dilated_masks[loc])

    # Alinear ligeros temblores de trípode (<8 px) al frame 0 para obtener una placa totalmente nítida.
    ref_gray = cv2.cvtColor(sampled_frames[0], cv2.COLOR_RGB2GRAY)
    ref_mask = sampled_masks[0]
    aligned_frames: list[np.ndarray] = [sampled_frames[0]]
    aligned_masks: list[np.ndarray] = [ref_mask]
    for fr, mk in zip(sampled_frames[1:], sampled_masks[1:], strict=False):
        h_mat = _estimate_bg_homography(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), ref_gray, mk, ref_mask)
        if h_mat is not None:
            aligned_frames.append(cv2.warpPerspective(fr, h_mat, (w, h), flags=cv2.INTER_LINEAR))
            aligned_masks.append(cv2.warpPerspective(mk, h_mat, (w, h), flags=cv2.INTER_NEAREST))
        else:
            aligned_frames.append(fr)
            aligned_masks.append(mk)

    plate, hole = build_temporal_median_plate(aligned_frames, aligned_masks)
    if np.any(hole):
        hole_dil = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        plate = lama.inpaint_crop(plate, hole_dil)

    with (
        VideoFrameReader(video_path) as reader,
        FfmpegVideoWriter(out_video, w, h, fps, audio_source=None, crf=18) as writer,
    ):
        for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
            loc = frame_idx - shot.start_frame
            if loc < 0 or loc >= n:
                continue
            m = dilated_masks[loc]
            if np.any(m):
                matched = _match_background_exposure(rgb, plate, m)
                out_rgb = _soft_blend_into_frame(rgb, matched, m)
            else:
                out_rgb = rgb
            writer.write_rgb(out_rgb)
            if on_progress is not None and ((loc + 1) % 30 == 0 or loc == n - 1):
                on_progress(loc + 1, n)
    return out_video


def _inpaint_moving_shot(
    video_path: Path,
    shot: Shot,
    dilated_masks: np.ndarray | PackedMaskSequence,
    fps: float,
    lama: LamaInpainterSession,
    out_video: Path,
    *,
    stride: int = 0,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Modo cámara en movimiento: LaMa en keyframes + flujo óptico entre ellos.

    LaMa se ejecuta sobre la marcha al llegar a cada keyframe (una sola lectura del plano): en
    memoria solo están los frames del tramo actual y los dos keyframes limpios que lo delimitan,
    en vez de todos los keyframes del plano (varios GB en planos largos a 1080p).
    """
    n, h, w = dilated_masks.shape
    eff_stride = int(stride) if int(stride) > 0 else (3 if lama.is_using_gpu else 6)
    kf_list = sorted(set(range(0, n, eff_stride)) | {n - 1})
    kf_set = set(kf_list)

    def _clean_keyframe(rgb_k: np.ndarray, k: int) -> np.ndarray:
        m_k = dilated_masks[k]
        if not np.any(m_k):
            return rgb_k
        # En cámara en movimiento, LaMa directo evita arrastrar objetos de primer plano con
        # paralaje (ej. personas frente a cámara) dentro del hueco del personaje borrado.
        return lama.inpaint_crop(rgb_k, m_k)

    # Exportar tramo a tramo rellenando frames intermedios con flujo óptico bidireccional.
    flow_w = min(w, _FLOW_MAX_W)
    flow_h = max(16, int(round(h * (flow_w / max(1, w)))))

    def _gray_small(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(cv2.resize(img, (flow_w, flow_h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    with (
        VideoFrameReader(video_path) as reader,
        FfmpegVideoWriter(out_video, w, h, fps, audio_source=None, crf=18) as writer,
    ):
        seg_frames: list[np.ndarray] = []
        kf_cursor = 0
        clean_prev: np.ndarray | None = None

        for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
            loc = frame_idx - shot.start_frame
            if loc < 0 or loc >= n:
                continue
            frame = rgb.copy()
            seg_frames.append(frame)
            clean_cur = _clean_keyframe(frame, loc) if loc in kf_set else None
            if loc == kf_list[0]:
                clean_prev = clean_cur

            if kf_cursor + 1 < len(kf_list) and loc == kf_list[kf_cursor + 1]:
                a, b = kf_list[kf_cursor], kf_list[kf_cursor + 1]
                clean_a, clean_b = clean_prev, clean_cur
                assert clean_a is not None and clean_b is not None
                if kf_cursor == 0:
                    writer.write_rgb(clean_a)
                gap = b - a
                if gap > 1:
                    grays = [_gray_small(fr) for fr in seg_frames]
                    fwd_warps: list[np.ndarray] = []
                    cur = clean_a
                    for j in range(1, gap):
                        fl = cv2.calcOpticalFlowFarneback(grays[j], grays[j - 1], None, 0.5, 2, 13, 2, 5, 1.1, 0)
                        cur = _warp_rgb_with_flow(cur, fl)
                        fwd_warps.append(cur)

                    bwd_warps: list[np.ndarray] = []
                    cur = clean_b
                    for j in range(gap - 1, 0, -1):
                        fl = cv2.calcOpticalFlowFarneback(grays[j], grays[j + 1], None, 0.5, 2, 13, 2, 5, 1.1, 0)
                        cur = _warp_rgb_with_flow(cur, fl)
                        bwd_warps.append(cur)
                    bwd_warps.reverse()

                    for j in range(1, gap):
                        f_loc = a + j
                        t = j / float(gap)
                        mix = np.clip(
                            (1.0 - t) * fwd_warps[j - 1].astype(np.float32)
                            + t * bwd_warps[j - 1].astype(np.float32),
                            0.0,
                            255.0,
                        ).astype(np.uint8)
                        writer.write_rgb(_soft_blend_into_frame(seg_frames[j], mix, dilated_masks[f_loc]))
                writer.write_rgb(clean_b)
                if on_progress is not None:
                    on_progress(b + 1, n)
                seg_frames = [seg_frames[-1]]
                clean_prev = clean_b
                kf_cursor += 1
            elif len(kf_list) == 1 and loc == 0:
                assert clean_prev is not None
                writer.write_rgb(clean_prev)
                if on_progress is not None:
                    on_progress(1, n)
    return out_video


class HybridVideoInpainter:
    """Implementa `BackgroundInpainter`: detecta cámara fija/móvil y exporta `clean_bg/shot_XXX.mp4`."""

    def __init__(self, lama_model_path: Path, *, prefer_gpu: bool = True) -> None:
        self._lama = LamaInpainterSession(lama_model_path, prefer_gpu=prefer_gpu)

    def close(self) -> None:
        self._lama.close()

    def __enter__(self) -> HybridVideoInpainter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def inpaint_shot(
        self,
        video_path: Path,
        shot: Shot,
        mask_paths: list[Path],
        out_video: Path,
        *,
        fps: float = 30.0,
        stride: int = 0,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Genera un MP4 del plano `shot` con los personajes borrados del fondo."""
        n = shot.frame_count
        union = merge_union_masks(mask_paths, n)
        if union is None or not union.any():
            return video_path

        h, w = union.height, union.width
        dilated = dilate_inpaint_masks(union, height=h)
        del union

        # Muestrear ~12 frames pequeños para clasificar cámara fija vs. en movimiento.
        probe_step = max(1, n // 12)
        probe_set = set(range(0, n, probe_step)) | {n - 1}
        small_w = min(w, 420)
        small_h = max(16, int(round(h * (small_w / max(1, w)))))
        probe_frames: list[np.ndarray] = []
        probe_masks: list[np.ndarray] = []
        with VideoFrameReader(video_path) as reader:
            for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
                loc = frame_idx - shot.start_frame
                if loc in probe_set and 0 <= loc < n:
                    probe_frames.append(cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA))
                    probe_masks.append(
                        cv2.resize(dilated[loc], (small_w, small_h), interpolation=cv2.INTER_NEAREST)
                    )

        out_video.parent.mkdir(parents=True, exist_ok=True)
        if detect_static_camera(probe_frames, probe_masks):
            return _inpaint_static_shot(
                video_path, shot, dilated, fps, self._lama, out_video, on_progress=on_progress
            )
        return _inpaint_moving_shot(
            video_path,
            shot,
            dilated,
            fps,
            self._lama,
            out_video,
            stride=stride,
            on_progress=on_progress,
        )
