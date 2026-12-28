"""Extracción de pose 2D multi-estilo (RTMPose Human-Art) y suavizado offline sin lag."""

from __future__ import annotations

import gc
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from curituber.avatar.onnx_runner import _select_providers
from curituber.avatar.pose_points import MIN_CONFIDENCE
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.video.contracts import CharacterTrack, Shot, TargetSpec
from curituber.video.io import VideoFrameReader
from curituber.video.masks import PackedMaskSequence, load_mask_sequence

_IN_W, _IN_H = 192, 256
_SIMCC_RATIO = 2.0
_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_COCO_TO_POSE = (
    NOSE,
    LEFT_EYE,
    RIGHT_EYE,
    LEFT_EAR,
    RIGHT_EAR,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)
_COCO_MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
_KEY_CONF_MIN = 0.22
_DISTAL_JOINTS = frozenset(
    {LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE}
)
_LIMB_PARENT_LIMITS: tuple[tuple[int, int, float], ...] = (
    (LEFT_ELBOW, LEFT_WRIST, 1.30),
    (RIGHT_ELBOW, RIGHT_WRIST, 1.30),
    (LEFT_SHOULDER, LEFT_ELBOW, 1.35),
    (RIGHT_SHOULDER, RIGHT_ELBOW, 1.35),
    (LEFT_KNEE, LEFT_ANKLE, 1.45),
    (RIGHT_KNEE, RIGHT_ANKLE, 1.45),
)
_LR_BODY_PAIRS: tuple[tuple[int, int], ...] = (
    (LEFT_EYE, RIGHT_EYE),
    (LEFT_EAR, RIGHT_EAR),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_ELBOW, RIGHT_ELBOW),
    (LEFT_WRIST, RIGHT_WRIST),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_KNEE, RIGHT_KNEE),
    (LEFT_ANKLE, RIGHT_ANKLE),
)


def _segments_intersect_2d(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:
    """True si los segmentos cerrados `ab` y `cd` se cruzan propiamente en 2D."""

    def _cross(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    d1 = _cross(a, b, c)
    d2 = _cross(a, b, d)
    d3 = _cross(c, d, a)
    d4 = _cross(c, d, b)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _swap_pair(frame_pose: np.ndarray, left_i: int, right_i: int) -> None:
    tmp = frame_pose[left_i].copy()
    frame_pose[left_i] = frame_pose[right_i]
    frame_pose[right_i] = tmp


def _crop_warp(box_px: tuple[float, float, float, float], pad: float = 1.25) -> np.ndarray:
    """Matriz afín 2×3 que encuadra `box_px=(x0,y0,x1,y1)` en el recorte 192×256 de RTMPose."""
    x0, y0, x1, y1 = box_px
    bw = max(16.0, (x1 - x0) * pad)
    bh = max(16.0, (y1 - y0) * pad)
    scale = min(_IN_W / bw, _IN_H / bh)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    return np.array(
        [[scale, 0.0, 0.5 * _IN_W - cx * scale], [0.0, scale, 0.5 * _IN_H - cy * scale]],
        dtype=np.float32,
    )


def _decode_simcc_subpixel(scores: np.ndarray, window: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Decodifica posición subpíxel en SimCC promediando alrededor del pico (±window bins)."""
    n_joints, n_bins = scores.shape
    peaks = scores.argmax(axis=1)
    max_vals = scores[np.arange(n_joints), peaks].astype(np.float32)
    coords = np.empty((n_joints,), dtype=np.float32)
    for j in range(n_joints):
        p = int(peaks[j])
        lo = max(0, p - window)
        hi = min(n_bins, p + window + 1)
        w = np.maximum(scores[j, lo:hi].astype(np.float32), 0.0)
        w_sum = float(w.sum())
        if w_sum > 1e-6:
            bins = np.arange(lo, hi, dtype=np.float32)
            coords[j] = float(np.dot(bins, w) / w_sum) / _SIMCC_RATIO
        else:
            coords[j] = float(p) / _SIMCC_RATIO
    return coords, max_vals


def _box_from_pose(points: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """Estima la caja normalizada `[x0, y0, x1, y1]` cubriendo los puntos detectados."""
    vis = points[:, 2] >= _KEY_CONF_MIN
    if int(vis.sum()) < 3:
        return None
    xs = points[vis, 0]
    ys = points[vis, 1]
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    span_x = max(0.06, x1 - x0)
    span_y = max(0.10, y1 - y0)
    pad_top = 0.22 * span_y
    pad_bot = 0.10 * span_y
    pad_side = 0.25 * span_x
    return np.array(
        [
            max(0.0, x0 - pad_side),
            max(0.0, y0 - pad_top),
            min(1.0, x1 + pad_side),
            min(1.0, y1 + pad_bot),
        ],
        dtype=np.float32,
    )


def _box_from_mask(mask: np.ndarray) -> np.ndarray | None:
    """Caja normalizada `[x0, y0, x1, y1]` a partir de una máscara binaria `(H, W)`."""
    ys, xs = np.where(mask > 0)
    if ys.size < 16:
        return None
    h, w = mask.shape[:2]
    return np.array(
        [
            float(xs.min()) / max(1, w),
            float(ys.min()) / max(1, h),
            float(xs.max() + 1) / max(1, w),
            float(ys.max() + 1) / max(1, h),
        ],
        dtype=np.float32,
    )


def _estimate_torso_scales(pose: np.ndarray, boxes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Escala de referencia por frame (altura del torso en coords normalizadas)."""
    n = pose.shape[0]
    scales = np.full((n,), 0.22, dtype=np.float32)
    for i in range(n):
        if not valid[i]:
            continue
        ls, rs = pose[i, LEFT_SHOULDER], pose[i, RIGHT_SHOULDER]
        lh, rh = pose[i, LEFT_HIP], pose[i, RIGHT_HIP]
        if ls[2] >= _KEY_CONF_MIN and rs[2] >= _KEY_CONF_MIN and lh[2] >= _KEY_CONF_MIN and rh[2] >= _KEY_CONF_MIN:
            sh = 0.5 * (ls[:2] + rs[:2])
            hip = 0.5 * (lh[:2] + rh[:2])
            scales[i] = max(0.08, float(np.linalg.norm(hip - sh)))
        else:
            bh = float(boxes[i, 3] - boxes[i, 1])
            scales[i] = max(0.08, bh * 0.35)
    return scales


def _reject_pose_outliers(
    pose: np.ndarray,
    boxes: np.ndarray,
    valid: np.ndarray,
    *,
    median_radius: int = 3,
) -> np.ndarray:
    """Anula saltos imposibles (picos bimodales en muñecas/rodillas) antes de suavizar."""
    out = pose.copy()
    n = out.shape[0]
    if n < 5:
        return out
    scales = _estimate_torso_scales(out, boxes, valid)

    # 1. Descartar segmentos con estiramiento anatómicamente imposible.
    for parent, child, max_mult in _LIMB_PARENT_LIMITS:
        for i in range(n):
            if not valid[i]:
                continue
            if out[i, parent, 2] >= _KEY_CONF_MIN and out[i, child, 2] >= _KEY_CONF_MIN:
                dist = float(np.linalg.norm(out[i, child, :2] - out[i, parent, :2]))
                if dist > max_mult * float(scales[i]):
                    out[i, child, 2] = 0.0

    # 2. Comparar cada articulación contra su mediana temporal local para rechazar saltos bruscos.
    for idx in _COCO_TO_POSE:
        is_distal = idx in _DISTAL_JOINTS
        xy = out[:, idx, :2].copy()
        conf = out[:, idx, 2].copy()
        for i in range(n):
            if not valid[i] or conf[i] < _KEY_CONF_MIN:
                continue
            lo = max(0, i - median_radius)
            hi = min(n, i + median_radius + 1)
            win_ok = valid[lo:hi] & (conf[lo:hi] >= _KEY_CONF_MIN)
            if int(win_ok.sum()) < 3:
                continue
            med = np.median(xy[lo:hi][win_ok], axis=0)
            jump = float(np.linalg.norm(xy[i] - med))
            # Umbral más estricto en articulaciones distales de baja confianza (evita manos locas).
            if conf[i] < 0.50:
                limit = (0.28 if is_distal else 0.24) * float(scales[i])
            else:
                limit = (0.65 if is_distal else 0.48) * float(scales[i])
            if jump > limit:
                out[i, idx, 2] = 0.0
    return out


def _interpolate_short_gaps(
    values: np.ndarray,
    valid: np.ndarray,
    max_gap: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Rellena huecos breves (`<= max_gap` frames) con interpolación suave (coseno en huecos largos)."""
    out = values.copy()
    mask = valid.copy()
    n = int(mask.shape[0])
    i = 0
    while i < n:
        if mask[i]:
            i += 1
            continue
        start = i
        while i < n and not mask[i]:
            i += 1
        end = i
        gap = end - start
        if start > 0 and end < n and gap <= max_gap:
            a = out[start - 1]
            b = out[end]
            for k in range(gap):
                u = (k + 1) / (gap + 1)
                t = 0.5 - 0.5 * math.cos(math.pi * u) if gap > 6 else u
                out[start + k] = (1.0 - t) * a + t * b
                mask[start + k] = True
    return out, mask


def _gaussian_smooth_1d(
    arr: np.ndarray,
    valid: np.ndarray,
    *,
    radius: int = 2,
    conf_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Suavizado gaussiano bidireccional (cero desfase) ponderado por confianza."""
    if radius <= 0 or arr.shape[0] < 3:
        return arr.copy()
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(0.85, radius * 0.70)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)

    out = arr.copy()
    n = arr.shape[0]
    for i in range(n):
        if not valid[i]:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        sub_valid = valid[lo:hi].astype(np.float32)
        if conf_weights is not None:
            sub_valid = sub_valid * np.clip(conf_weights[lo:hi], 0.15, 1.0)
        sub_w = weights[(lo - (i - radius)) : (hi - (i - radius))] * sub_valid
        w_sum = float(sub_w.sum())
        if w_sum > 1e-6:
            shape = (sub_w.shape[0],) + (1,) * (arr.ndim - 1)
            out[i] = np.sum(arr[lo:hi] * sub_w.reshape(shape), axis=0) / w_sum
    return out


def _reject_isolated_orientation_flips(pose: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Rechaza giros bruscos aislados (`<= 4` frames > 60°) rodeados de frames erguidos."""
    n = pose.shape[0]
    if n < 7:
        return pose
    out = pose.copy()
    rolls = np.zeros((n,), dtype=np.float32)
    has_torso = np.zeros((n,), dtype=np.bool_)
    for i in range(n):
        if not valid[i]:
            continue
        ls, rs = out[i, LEFT_SHOULDER], out[i, RIGHT_SHOULDER]
        lh, rh = out[i, LEFT_HIP], out[i, RIGHT_HIP]
        if min(ls[2], rs[2], lh[2], rh[2]) >= _KEY_CONF_MIN:
            dx = 0.5 * (float(ls[0] + rs[0]) - float(lh[0] + rh[0]))
            dy_up = 0.5 * (float(lh[1] + rh[1]) - float(ls[1] + rs[1]))
            rolls[i] = abs(math.degrees(math.atan2(dx, dy_up)))
            has_torso[i] = True

    i = 0
    while i < n:
        if not (has_torso[i] and rolls[i] > 55.0):
            i += 1
            continue
        start = i
        while i < n and has_torso[i] and rolls[i] > 55.0:
            i += 1
        end = i
        # Un falso disparo en un giro borroso dura 1-4 frames rodeado de postura erguida (< 30°).
        if (end - start) <= 4 and start >= 2 and end <= n - 2:
            left_upright = has_torso[start - 1] and rolls[start - 1] < 30.0
            right_upright = has_torso[end] and rolls[end] < 30.0
            if left_upright and right_upright:
                out[start:end, :, 2] = 0.0
    return out


def _fix_brief_whole_body_mirror_flips(
    pose: np.ndarray, valid: np.ndarray, *, max_len: int = 6
) -> np.ndarray:
    """Corrige espejados breves izq<->der del cuerpo entero (<=6 frames en armaduras simétricas)."""
    out = pose.copy()
    n = out.shape[0]
    if n < 6:
        return out
    sh_ok = (
        valid
        & (out[:, LEFT_SHOULDER, 2] >= _KEY_CONF_MIN)
        & (out[:, RIGHT_SHOULDER, 2] >= _KEY_CONF_MIN)
    )
    sh_dx = out[:, LEFT_SHOULDER, 0] - out[:, RIGHT_SHOULDER, 0]

    i = 1
    while i < n - 1:
        if not sh_ok[i] or abs(float(sh_dx[i])) < 0.02:
            i += 1
            continue
        cur_sign = 1.0 if float(sh_dx[i]) > 0.0 else -1.0
        start = i
        while i < n and sh_ok[i] and float(sh_dx[i]) * cur_sign > 0.015:
            i += 1
        end = i
        run_len = end - start
        if run_len > max_len or start < 2 or end > n - 2:
            continue
        # Buscar anclas estables justo antes y después (hasta 2 frames de transición por perfil).
        before_dx = 0.0
        for b in (start - 1, start - 2):
            if b >= 0 and sh_ok[b] and float(sh_dx[b]) * cur_sign < -0.04:
                before_dx = float(sh_dx[b])
                break
        after_dx = 0.0
        for a in (end, end + 1):
            if a < n and sh_ok[a] and float(sh_dx[a]) * cur_sign < -0.04:
                after_dx = float(sh_dx[a])
                break
        if before_dx != 0.0 and after_dx != 0.0:
            for f in range(start, end):
                for li, ri in _LR_BODY_PAIRS:
                    _swap_pair(out[f], li, ri)
    return out


def _fix_anatomical_arm_swaps(
    pose: np.ndarray,
    boxes: np.ndarray,
    valid: np.ndarray,
    *,
    image_aspect: float = 1.0,
) -> np.ndarray:
    """Repara cruces anatómicamente imposibles de brazos/antebrazos frame a frame (sin arrastre).

    Evita que los codos crucen a través del pecho hacia el hombro contrario (y arrastra las muñecas
    cuando iban intercambiadas con ellos), y descruza muñecas cuando las manos están juntas frente
    al pecho o los antebrazos se estiran de forma imposible, preservando brazos cruzados reales.
    """
    out = pose.copy()
    n = out.shape[0]
    scales = _estimate_torso_scales(out, boxes, valid)
    asp = max(0.3, float(image_aspect))

    def _pt(p: np.ndarray) -> np.ndarray:
        return np.array([float(p[0]) * asp, float(p[1])], dtype=np.float32)

    for i in range(n):
        if not valid[i]:
            continue
        ls, rs = out[i, LEFT_SHOULDER], out[i, RIGHT_SHOULDER]
        le, re = out[i, LEFT_ELBOW], out[i, RIGHT_ELBOW]
        if min(ls[2], rs[2], le[2], re[2]) < _KEY_CONF_MIN:
            continue

        p_ls, p_rs = _pt(ls), _pt(rs)
        sh_vec = p_ls - p_rs
        sh_span = float(np.linalg.norm(sh_vec))
        if sh_span < 0.045 or abs(float(sh_vec[0])) < 0.035:
            continue
        u_sh = sh_vec / sh_span

        p_le, p_re = _pt(le), _pt(re)
        el_proj_diff = float(np.dot(p_le - p_re, u_sh))
        d_keep = float(np.linalg.norm(p_le - p_ls) + np.linalg.norm(p_re - p_rs))
        d_swap = float(np.linalg.norm(p_re - p_ls) + np.linalg.norm(p_le - p_rs))
        cross_upper = _segments_intersect_2d(p_ls, p_le, p_rs, p_re)

        lw, rw = out[i, LEFT_WRIST], out[i, RIGHT_WRIST]
        wrists_ok = min(lw[2], rw[2]) >= _KEY_CONF_MIN

        # 1. Codos cruzados a través del torso hacia el hombro opuesto -> siempre es un swap L<->R.
        if (cross_upper or el_proj_diff < -0.35 * sh_span) and d_swap < 0.84 * d_keep:
            _swap_pair(out[i], LEFT_ELBOW, RIGHT_ELBOW)
            p_le, p_re = p_re, p_le
            if wrists_ok:
                p_lw, p_rw = _pt(lw), _pt(rw)
                dw_keep = float(np.linalg.norm(p_lw - p_le) + np.linalg.norm(p_rw - p_re))
                dw_swap = float(np.linalg.norm(p_rw - p_le) + np.linalg.norm(p_lw - p_re))
                if dw_swap < 0.90 * dw_keep:
                    _swap_pair(out[i], LEFT_WRIST, RIGHT_WRIST)
            continue

        # 2. Codos correctos: revisar cruces imposibles de muñecas o manos muy juntas al frente.
        if not wrists_ok:
            continue
        p_lw, p_rw = _pt(lw), _pt(rw)
        dl_keep = float(np.linalg.norm(p_lw - p_le))
        dr_keep = float(np.linalg.norm(p_rw - p_re))
        dl_swap = float(np.linalg.norm(p_rw - p_le))
        dr_swap = float(np.linalg.norm(p_lw - p_re))
        dw_keep = dl_keep + dr_keep
        dw_swap = dl_swap + dr_swap
        cross_forearms = _segments_intersect_2d(p_le, p_lw, p_re, p_rw)
        wr_proj_diff = float(np.dot(p_lw - p_rw, u_sh))
        torso_s = max(0.10, float(scales[i]))

        # 2a. Antebrazos estirados imposiblemente cruzando todo el torso (cada muñeca junto al codo opuesto).
        overstretched_swap = (
            (cross_forearms or (el_proj_diff > 0.0 and wr_proj_diff < -0.20 * sh_span))
            and max(dl_keep, dr_keep) > 0.85 * torso_s
            and dw_swap < 0.58 * dw_keep
            and max(dl_swap, dr_swap) < 0.72 * torso_s
        )
        # 2b. Manos juntas frente al pecho con micro-cruce L<->R (preserva cruces amplios en X).
        wrist_sep = float(np.linalg.norm(p_lw - p_rw))
        close_micro_swap = (
            cross_forearms
            and wrist_sep < 0.28 * torso_s
            and dw_swap < 0.92 * dw_keep
        )
        if overstretched_swap or close_micro_swap:
            _swap_pair(out[i], LEFT_WRIST, RIGHT_WRIST)
    return out


def _unswap_crossed_arms(pose: np.ndarray, valid: np.ndarray, *, max_run: int = 3) -> np.ndarray:
    """Deshace intercambios aislados (1..3 frames) comparando antes Y después sin arrastrar errores."""
    out = pose.copy()
    n = out.shape[0]
    if n < 3:
        return out
    for left_i, right_i in ((LEFT_ELBOW, RIGHT_ELBOW), (LEFT_WRIST, RIGHT_WRIST)):
        i = 1
        while i < n - 1:
            if not (valid[i - 1] and valid[i]):
                i += 1
                continue
            pl0, pr0 = out[i - 1, left_i], out[i - 1, right_i]
            pl1, pr1 = out[i, left_i], out[i, right_i]
            if min(pl0[2], pr0[2], pl1[2], pr1[2]) < _KEY_CONF_MIN:
                i += 1
                continue
            sep = float(np.linalg.norm(pl0[:2] - pr0[:2]))
            d_keep = float(np.linalg.norm(pl1[:2] - pl0[:2]) + np.linalg.norm(pr1[:2] - pr0[:2]))
            d_swap = float(np.linalg.norm(pl1[:2] - pr0[:2]) + np.linalg.norm(pr1[:2] - pl0[:2]))
            if not (sep > 0.06 and d_swap + 0.05 < 0.55 * d_keep):
                i += 1
                continue

            # Exigir confirmación posterior en 1..max_run frames de que los lados vuelven al orden original
            # (impide bloquear los brazos al revés tras un giro real del cuerpo).
            end = -1
            for k in range(1, max_run + 1):
                nxt = i + k
                if nxt >= n or not valid[nxt]:
                    break
                pln, prn = out[nxt, left_i], out[nxt, right_i]
                if min(pln[2], prn[2]) < _KEY_CONF_MIN:
                    continue
                same_ord = float(
                    np.linalg.norm(pln[:2] - pl0[:2]) + np.linalg.norm(prn[:2] - pr0[:2])
                )
                flip_ord = float(
                    np.linalg.norm(pln[:2] - pr0[:2]) + np.linalg.norm(prn[:2] - pl0[:2])
                )
                if same_ord < 0.75 * flip_ord:
                    end = nxt
                    break
            if end > i:
                for f in range(i, end):
                    if valid[f] and min(out[f, left_i, 2], out[f, right_i, 2]) >= _KEY_CONF_MIN:
                        _swap_pair(out[f], left_i, right_i)
                i = end
            else:
                i += 1
    return out


def smooth_track_offline(
    track: CharacterTrack,
    *,
    radius: int = 2,
    max_gap: int = 60,
    image_aspect: float = 1.0,
) -> CharacterTrack:
    """Rechaza saltos, descruza swaps L<->R, interpola pérdidas breves y suaviza sin lag."""
    n = track.frame_count
    if n < 3:
        return track

    boxes, valid = _interpolate_short_gaps(track.boxes, track.valid, max_gap=max_gap)
    boxes = _gaussian_smooth_1d(boxes, valid, radius=max(radius, 3))
    pose = _reject_isolated_orientation_flips(track.pose_2d, valid)
    pose = _fix_brief_whole_body_mirror_flips(pose, valid)
    pose = _fix_anatomical_arm_swaps(pose, boxes, valid, image_aspect=image_aspect)
    pose = _unswap_crossed_arms(pose, valid)
    pose = _reject_pose_outliers(pose, boxes, valid)

    for idx in _COCO_TO_POSE:
        lm_valid = (pose[:, idx, 2] >= _KEY_CONF_MIN) & valid
        xy, lm_valid = _interpolate_short_gaps(pose[:, idx, :2], lm_valid, max_gap=max_gap)
        filled = lm_valid & (pose[:, idx, 2] < _KEY_CONF_MIN)
        pose[filled, idx, 2] = 0.35

        # Suavizar más fuerte las extremidades distales para evitar temblor en manos/pies.
        r = radius + 1 if idx in _DISTAL_JOINTS else radius
        xy = _gaussian_smooth_1d(xy, lm_valid, radius=r, conf_weights=pose[:, idx, 2])
        pose[:, idx, :2] = xy
        # Suavizar también la confianza evita que una extremidad parpadee ON/OFF en el solver.
        pose[:, idx, 2] = _gaussian_smooth_1d(pose[:, idx, 2], valid, radius=radius)

    return CharacterTrack(
        target_id=track.target_id,
        shot_index=track.shot_index,
        start_frame=track.start_frame,
        end_frame=track.end_frame,
        pose_2d=pose,
        boxes=boxes,
        mouth_open=track.mouth_open.copy(),
        valid=valid,
        pose_depth=track.pose_depth.copy() if track.pose_depth is not None else None,
    )


class RtmPoseSession:
    """Sesión persistente de RTMPose Human-Art para inferencia rápida frame a frame."""

    def __init__(self, model_path: Path, *, prefer_gpu: bool = True) -> None:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        providers = _select_providers(prefer_gpu)
        try:
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=providers
            )
        except Exception:
            if providers == ["CPUExecutionProvider"]:
                raise
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        self._input_name = self._session.get_inputs()[0].name

    def infer_box(
        self,
        rgb: np.ndarray,
        box_norm: np.ndarray | None = None,
        *,
        flip_tta: bool = True,
        pad: float = 1.25,
    ) -> np.ndarray:
        """Devuelve `(33, 3)` `(x_norm, y_norm, confianza)` en coordenadas del frame completo."""
        h, w = rgb.shape[:2]
        if box_norm is None:
            box_px = (0.0, 0.0, float(w), float(h))
            eff_pad = 1.05
        else:
            box_px = (
                float(box_norm[0]) * w,
                float(box_norm[1]) * h,
                float(box_norm[2]) * w,
                float(box_norm[3]) * h,
            )
            eff_pad = pad

        warp = _crop_warp(box_px, pad=eff_pad)
        crop = cv2.warpAffine(
            rgb,
            warp,
            (_IN_W, _IN_H),
            flags=cv2.INTER_AREA if warp[0, 0] < 1.0 else cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if flip_tta:
            batch = np.stack([crop, crop[:, ::-1]]).astype(np.float32)
        else:
            batch = crop[None, ...].astype(np.float32)

        tensor = np.transpose((batch - _MEAN) / _STD, (0, 3, 1, 2))
        simcc_x, simcc_y = self._session.run(None, {self._input_name: tensor})

        if flip_tta:
            other_x = np.roll(simcc_x[1][_COCO_MIRROR][:, ::-1], -1, axis=1)
            other_y = simcc_y[1][_COCO_MIRROR]
            score_x = 0.5 * (simcc_x[0] + other_x)
            score_y = 0.5 * (simcc_y[0] + other_y)
        else:
            score_x = simcc_x[0]
            score_y = simcc_y[0]

        cx, max_x = _decode_simcc_subpixel(score_x)
        cy, max_y = _decode_simcc_subpixel(score_y)
        crop_xy = np.stack([cx, cy], axis=1)
        image_xy = (crop_xy - warp[:, 2]) / warp[0, 0]
        conf = np.minimum(max_x, max_y)

        points = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
        for coco, idx in enumerate(_COCO_TO_POSE):
            points[idx, :2] = np.clip(image_xy[coco] / (max(1, w), max(1, h)), 0.0, 1.0)
            points[idx, 2] = float(np.clip(conf[coco], 0.0, 1.0))
        return points


def _rotate_points_back(pts: np.ndarray, rot_code: int) -> np.ndarray:
    """Devuelve coordenadas normalizadas `(x, y)` de un frame rotado al frame original."""
    out = pts.copy()
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        # En 90° CW: x' = 1 - y, y' = x  =>  x = y', y = 1 - x'
        out[:, 0] = y
        out[:, 1] = 1.0 - x
    elif rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        # En 90° CCW: x' = y, y' = 1 - x =>  x = 1 - y', y = x'
        out[:, 0] = 1.0 - y
        out[:, 1] = x
    elif rot_code == cv2.ROTATE_180:
        out[:, 0] = 1.0 - x
        out[:, 1] = 1.0 - y
    return out


def _rotate_box_norm(box: np.ndarray, rot_code: int) -> np.ndarray:
    """Transforma una caja `[x0, y0, x1, y1]` al sistema de coordenadas de una imagen rotada."""
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        return np.array([1.0 - y1, x0, 1.0 - y0, x1], dtype=np.float32)
    if rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        return np.array([y0, 1.0 - x1, y1, 1.0 - x0], dtype=np.float32)
    if rot_code == cv2.ROTATE_180:
        return np.array([1.0 - x1, 1.0 - y1, 1.0 - x0, 1.0 - y0], dtype=np.float32)
    return box


def _pose_core_score(pts: np.ndarray) -> float:
    """Confianza media en tronco y cabeza (indicador fiable de que la orientación es correcta)."""
    core = (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
    return float(np.mean([pts[i, 2] for i in core]))


def _torso_tilt_deg(pts: np.ndarray) -> float:
    """Inclinación absoluta del torso respecto a la vertical (0° erguido, 180° invertido)."""
    ls, rs = pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER]
    lh, rh = pts[LEFT_HIP], pts[RIGHT_HIP]
    if min(ls[2], rs[2], lh[2], rh[2]) < _KEY_CONF_MIN:
        return 0.0
    dx = 0.5 * (float(ls[0] + rs[0]) - float(lh[0] + rh[0]))
    dy_up = 0.5 * (float(lh[1] + rh[1]) - float(ls[1] + rs[1]))
    return abs(math.degrees(math.atan2(dx, dy_up)))


def _infer_acrobatic_fallback(
    session: RtmPoseSession,
    rgb: np.ndarray,
    crop_box: np.ndarray | None,
    base_pts: np.ndarray,
    *,
    pad: float = 1.35,
    already_tilted: bool = False,
) -> np.ndarray:
    """Prueba rotaciones 90°/180° con histéresis para evitar falsos giros en desenfoque erguido."""
    best_pts = base_pts
    best_score = _pose_core_score(base_pts)
    # Si veníamos erguidos exigir ventaja clara (+0.14 y >= 0.38); en acrobacia continua ser más ágil.
    min_gain = 0.06 if already_tilted else 0.14
    min_abs = 0.30 if already_tilted else 0.38
    for rot_code in (cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        rot_rgb = cv2.rotate(rgb, rot_code)
        rot_box = _rotate_box_norm(crop_box, rot_code) if crop_box is not None else None
        cand = session.infer_box(rot_rgb, rot_box, flip_tta=True, pad=pad)
        score = _pose_core_score(cand)
        if score >= min_abs and score > best_score + min_gain:
            best_score = score
            best_pts = _rotate_points_back(cand, rot_code)
    return best_pts


def _predict_box_with_velocity(prev_box: np.ndarray, vel_xy: np.ndarray) -> np.ndarray:
    """Desplaza suavemente `prev_box` siguiendo la velocidad lateral/vertical del personaje."""
    dx = float(np.clip(vel_xy[0] * 0.70, -0.10, 0.10))
    dy = float(np.clip(vel_xy[1] * 0.70, -0.08, 0.08))
    return np.array(
        [
            max(0.0, float(prev_box[0]) + dx),
            max(0.0, float(prev_box[1]) + dy),
            min(1.0, float(prev_box[2]) + dx),
            min(1.0, float(prev_box[3]) + dy),
        ],
        dtype=np.float32,
    )


def extract_shot_pose_track(
    video_path: Path,
    shot: Shot,
    target: TargetSpec,
    model_path: Path,
    *,
    mask_npz: Path | None = None,
    audio_mouth: np.ndarray | None = None,
    prefer_gpu: bool = True,
    session: RtmPoseSession | None = None,
) -> CharacterTrack:
    """Extrae y suaviza la trayectoria 2D de un personaje durante `shot`.

    `session` permite reutilizar una `RtmPoseSession` ya abierta entre personajes y planos
    (la inferencia no guarda estado, así que el resultado es idéntico); si no se pasa, se abre
    una propia y se libera al terminar.
    """
    n = shot.frame_count
    pose_2d = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    boxes = np.zeros((n, 4), dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)
    mouth = np.zeros((n,), dtype=np.float32)
    if audio_mouth is not None:
        end = min(audio_mouth.shape[0], shot.end_frame)
        if end > shot.start_frame:
            mouth[: end - shot.start_frame] = audio_mouth[shot.start_frame : end]

    # Máscaras a 1 bit por píxel: se desempaqueta solo el frame que se está procesando.
    masks: PackedMaskSequence | None = None
    if mask_npz is not None:
        masks = load_mask_sequence(mask_npz)

    own_session = session is None
    if session is None:
        session = RtmPoseSession(model_path, prefer_gpu=prefer_gpu)
    prev_box: np.ndarray | None = None
    box_vel = np.zeros((2,), dtype=np.float32)
    prev_tilted = False
    lost_streak = 0
    image_aspect = 1.0

    try:
        with VideoFrameReader(video_path) as reader:
            for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
                local_i = frame_idx - shot.start_frame
                if local_i < 0 or local_i >= n:
                    continue
                h, w = rgb.shape[:2]
                image_aspect = float(w) / max(1.0, float(h))

                crop_box: np.ndarray | None = None
                frame_rgb = rgb
                if masks is not None and local_i < len(masks):
                    m = masks[local_i]
                    crop_box = _box_from_mask(m)
                    if crop_box is None:
                        prev_box = None
                        continue
                    m3 = (m > 0)[:, :, None]
                    frame_rgb = np.where(m3, rgb, 128).astype(np.uint8)
                elif prev_box is not None:
                    pred_box = _predict_box_with_velocity(prev_box, box_vel)
                    area = float((pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]))
                    crop_box = None if area > 0.55 else pred_box

                eff_pad = 1.25 if masks is not None else 1.50
                pts = session.infer_box(frame_rgb, crop_box, flip_tta=True, pad=eff_pad)
                confident = int((pts[:, 2] >= _KEY_CONF_MIN).sum())
                core_conf = _pose_core_score(pts)

                # Si falló en vertical (pino, voltereta, tumbado), probar rotaciones 90°/180°.
                trig_core = 0.34 if prev_tilted else 0.26
                if confident < 5 or core_conf < trig_core:
                    pts = _infer_acrobatic_fallback(
                        session, frame_rgb, crop_box, pts, pad=eff_pad, already_tilted=prev_tilted
                    )
                    confident = int((pts[:, 2] >= _KEY_CONF_MIN).sum())
                    core_conf = _pose_core_score(pts)

                # Respaldo a frame entero: si el recorte actual quedó vacío (<0.30, p. ej. salto rápido
                # cruzando el plano) recuperar al instante; si aún ve a alguien, no saltar a otra persona.
                if masks is None and crop_box is not None and (confident < 5 or core_conf < 0.35):
                    pts_full = session.infer_box(rgb, None, flip_tta=True)
                    full_core = _pose_core_score(pts_full)
                    cand_box = _box_from_pose(pts_full, w, h)
                    crop_empty = core_conf < 0.30 and full_core >= 0.44
                    same_region = True
                    if not crop_empty and cand_box is not None and prev_box is not None and lost_streak < 8:
                        prev_cx = 0.5 * float(prev_box[0] + prev_box[2])
                        cand_cx = 0.5 * float(cand_box[0] + cand_box[2])
                        same_region = abs(cand_cx - prev_cx) <= 0.32
                    if full_core > core_conf + 0.05 and (crop_empty or same_region):
                        pts = pts_full
                        confident = int((pts[:, 2] >= _KEY_CONF_MIN).sum())

                pose_2d[local_i] = pts
                det_box = crop_box if masks is not None else _box_from_pose(pts, w, h)
                if det_box is not None and (confident >= 3 or masks is not None):
                    if prev_box is not None:
                        prev_c = np.array(
                            [0.5 * (prev_box[0] + prev_box[2]), 0.5 * (prev_box[1] + prev_box[3])],
                            dtype=np.float32,
                        )
                        cur_c = np.array(
                            [0.5 * (det_box[0] + det_box[2]), 0.5 * (det_box[1] + det_box[3])],
                            dtype=np.float32,
                        )
                        box_vel = 0.55 * box_vel + 0.45 * (cur_c - prev_c)
                    else:
                        box_vel[:] = 0.0
                    boxes[local_i] = det_box
                    valid[local_i] = True
                    prev_box = det_box
                    prev_tilted = _torso_tilt_deg(pts) > 40.0
                    lost_streak = 0
                else:
                    box_vel *= 0.6
                    lost_streak += 1
                    if lost_streak >= 10:
                        prev_box = None
                        prev_tilted = False
    finally:
        if own_session:
            del session
            gc.collect()

    raw = CharacterTrack(
        target_id=target.target_id,
        shot_index=shot.index,
        start_frame=shot.start_frame,
        end_frame=shot.end_frame,
        pose_2d=pose_2d,
        boxes=boxes,
        mouth_open=mouth,
        valid=valid,
    )
    return smooth_track_offline(raw, image_aspect=image_aspect)
