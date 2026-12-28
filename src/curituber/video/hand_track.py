"""Seguimiento offline conservador de manos y dedos 3D (prioriza estabilidad y cero saltos)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from curituber.core.topology import (
    HAND_LANDMARK_COUNT,
    LEFT_ELBOW,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_WRIST,
)
from curituber.tracking.hands import estimate_hand_openness
from curituber.video.contracts import CharacterTrack, Shot
from curituber.video.io import VideoFrameReader

_CROP_SIZE = 256
_WRIST_CONF_MIN = 0.28


def _hand_roi_pixels(
    pose_frame: np.ndarray,
    elbow_i: int,
    wrist_i: int,
    w: int,
    h: int,
) -> tuple[int, int, int, int, float] | None:
    """Devuelve `(x0, y0, x1, y1, fa_len_px)` centrado con contexto sobre la mano."""
    wr = pose_frame[wrist_i]
    if float(wr[2]) < _WRIST_CONF_MIN:
        return None
    wx, wy = float(wr[0]) * w, float(wr[1]) * h
    if wx < -20 or wx > w + 20 or wy < -20 or wy > h + 20:
        return None

    el = pose_frame[elbow_i]
    if float(el[2]) >= _WRIST_CONF_MIN:
        ex, ey = float(el[0]) * w, float(el[1]) * h
        dx, dy = wx - ex, wy - ey
        fa_len = max(24.0, math.hypot(dx, dy))
        cx = wx + 0.28 * dx
        cy = wy + 0.28 * dy
        side = int(round(np.clip(fa_len * 2.50, 128.0, min(w, h) * 0.58)))
    else:
        fa_len = min(w, h) * 0.16
        cx, cy = wx, wy
        side = int(round(np.clip(min(w, h) * 0.30, 128.0, 260.0)))

    half = side // 2
    x0 = max(0, min(w - 24, int(round(cx)) - half))
    y0 = max(0, min(h - 24, int(round(cy)) - half))
    x1 = min(w, x0 + side)
    y1 = min(h, y0 + side)
    if (x1 - x0) < 24 or (y1 - y0) < 24:
        return None
    return x0, y0, x1, y1, fa_len


def _prepare_hand_crop(rgb: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """Recorta, reescala a 256×256 con bicúbica y aplica enfoque muy suave."""
    x0, y0, x1, y1 = roi
    crop = cv2.resize(rgb[y0:y1, x0:x1], (_CROP_SIZE, _CROP_SIZE), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(crop, (0, 0), 1.0)
    return np.ascontiguousarray(cv2.addWeighted(crop, 1.20, blur, -0.20, 0))


def _pick_hand_in_crop(
    result: mp_vision.HandLandmarkerResult,
    expected_side: str,
    pose_elbow: np.ndarray,
    pose_wrist: np.ndarray,
    roi: tuple[int, int, int, int],
    fa_len_px: float,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Valida cercanía a la muñeca, lado, tamaño plausible de palma y sentido del antebrazo."""
    if not result.hand_landmarks or not result.hand_world_landmarks:
        return None
    x0, y0, x1, y1 = roi
    cw, ch = float(x1 - x0), float(y1 - y0)

    has_elbow = float(pose_elbow[2]) >= _WRIST_CONF_MIN
    fa_dx = (float(pose_wrist[0]) - float(pose_elbow[0])) * w
    fa_dy = (float(pose_wrist[1]) - float(pose_elbow[1])) * h
    fa_norm = math.hypot(fa_dx, fa_dy)

    best_score = float("inf")
    best_out: tuple[np.ndarray, np.ndarray, float] | None = None

    for idx, (img_lms, w_lms) in enumerate(
        zip(result.hand_landmarks, result.hand_world_landmarks, strict=False)
    ):
        if len(img_lms) < HAND_LANDMARK_COUNT or len(w_lms) < HAND_LANDMARK_COUNT:
            continue

        # 1. Validar lado (rechazar si MediaPipe está seguro de que es la mano contraria).
        penalty = 0.0
        if idx < len(result.handedness) and result.handedness[idx]:
            cat = result.handedness[idx][0]
            label = str(getattr(cat, "category_name", "")).lower()
            conf = float(getattr(cat, "score", 0.5) or 0.5)
            if label in ("left", "right") and label != expected_side:
                if conf > 0.72:
                    continue
                penalty = 0.08 * conf

        # 2. Distancia entre muñeca detectada y muñeca de RTMPose.
        wx_px = x0 + float(img_lms[0].x) * cw
        wy_px = y0 + float(img_lms[0].y) * ch
        wx_full, wy_full = wx_px / max(1, w), wy_px / max(1, h)
        dist = math.hypot(wx_full - float(pose_wrist[0]), wy_full - float(pose_wrist[1]))
        max_dist = max(0.09, 0.38 * max(cw / max(1, w), ch / max(1, h)))
        if dist > max_dist:
            continue

        # 3. Tamaño de palma plausible respecto al antebrazo (descarta pliegues de ropa/fondo).
        mx_px = x0 + float(img_lms[9].x) * cw
        my_px = y0 + float(img_lms[9].y) * ch
        palm_px = math.hypot(mx_px - wx_px, my_px - wy_px)
        if palm_px < 0.16 * fa_len_px or palm_px > 1.15 * fa_len_px:
            continue

        # 4. La palma no puede apuntar en sentido contrario al antebrazo (alucinación invertida).
        if has_elbow and fa_norm > 12.0 and palm_px > 4.0:
            dot = ((mx_px - wx_px) * fa_dx + (my_px - wy_px) * fa_dy) / (palm_px * fa_norm)
            if dot < -0.15:
                continue

        score = dist + penalty
        if score < best_score:
            best_score = score
            img_arr = np.empty((HAND_LANDMARK_COUNT, 2), dtype=np.float32)
            w_arr = np.empty((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
            for k in range(HAND_LANDMARK_COUNT):
                img_arr[k, 0] = np.clip((x0 + float(img_lms[k].x) * cw) / max(1, w), 0.0, 1.0)
                img_arr[k, 1] = np.clip((y0 + float(img_lms[k].y) * ch) / max(1, h), 0.0, 1.0)
                w_arr[k, 0] = float(w_lms[k].x)
                w_arr[k, 1] = float(w_lms[k].y)
                w_arr[k, 2] = float(w_lms[k].z)
            openness = estimate_hand_openness(w_arr)
            best_out = (w_arr, img_arr, openness)

    return best_out


def _drop_short_islands(valid: np.ndarray, *, min_len: int = 4) -> np.ndarray:
    """Elimina ráfagas aisladas de menos de `min_len` frames para evitar parpadeos en manos."""
    out = valid.copy()
    n = int(out.shape[0])
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        start = i
        while i < n and out[i]:
            i += 1
        if (i - start) < min_len:
            out[start:i] = False
    return out


def _reject_palm_flips(world: np.ndarray, valid: np.ndarray, *, radius: int = 3) -> np.ndarray:
    """Descarta frames donde la normal de la palma gira bruscamente > 75° respecto a sus vecinos."""
    out = valid.copy()
    n = int(out.shape[0])
    if n < 5:
        return out
    normals = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        if not out[i]:
            continue
        fwd = world[i, 9] - world[i, 0]
        side = world[i, 5] - world[i, 17]
        nrm = np.cross(fwd, side)
        norm = float(np.linalg.norm(nrm))
        if norm > 1e-6:
            normals[i] = nrm / norm
        else:
            out[i] = False

    cos_limit = math.cos(math.radians(75.0))
    for i in range(n):
        if not out[i]:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        win = normals[lo:hi][out[lo:hi]]
        if win.shape[0] < 3:
            continue
        ref = win.mean(axis=0)
        ref_n = float(np.linalg.norm(ref))
        if ref_n > 1e-4 and float(np.dot(normals[i], ref / ref_n)) < cos_limit:
            out[i] = False
    return out


def _interpolate_and_smooth_hand(
    world: np.ndarray,
    image: np.ndarray,
    openness: np.ndarray,
    valid: np.ndarray,
    *,
    max_gap: int = 8,
    radius: int = 3,
    min_run: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Limpia ráfagas cortas y giros de palma, interpola huecos breves y suaviza los 21 puntos."""
    n = int(valid.shape[0])
    w_out = world.copy()
    i_out = image.copy()
    o_out = openness.copy()
    v_out = _reject_palm_flips(w_out, valid)
    if min_run > 1:
        v_out = _drop_short_islands(v_out, min_len=min_run)

    idx = 0
    while idx < n:
        if v_out[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and not v_out[idx]:
            idx += 1
        end = idx
        gap = end - start
        if start > 0 and end < n and gap <= max_gap:
            for k in range(gap):
                u = (k + 1) / (gap + 1)
                t = 0.5 - 0.5 * math.cos(math.pi * u) if gap > 3 else u
                w_out[start + k] = (1.0 - t) * w_out[start - 1] + t * w_out[end]
                i_out[start + k] = (1.0 - t) * i_out[start - 1] + t * i_out[end]
                o_out[start + k] = (1.0 - t) * o_out[start - 1] + t * o_out[end]
                v_out[start + k] = True

    if n < 3 or radius <= 0:
        return w_out, i_out, o_out, v_out

    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(1.0, radius * 0.72)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)

    w_sm = w_out.copy()
    i_sm = i_out.copy()
    o_sm = o_out.copy()
    for t_i in range(n):
        if not v_out[t_i]:
            continue
        lo = max(0, t_i - radius)
        hi = min(n, t_i + radius + 1)
        sub_w = weights[(lo - (t_i - radius)) : (hi - (t_i - radius))] * v_out[lo:hi].astype(
            np.float32
        )
        w_sum = float(sub_w.sum())
        if w_sum > 1e-6:
            w_sm[t_i] = np.sum(w_out[lo:hi] * sub_w[:, None, None], axis=0) / w_sum
            i_sm[t_i] = np.sum(i_out[lo:hi] * sub_w[:, None, None], axis=0) / w_sum
            o_sm[t_i] = float(np.dot(o_out[lo:hi], sub_w) / w_sum)

    return w_sm, i_sm, np.clip(o_sm, 0.0, 1.0).astype(np.float32), v_out


def _make_video_hand_options(hand_model_path: Path) -> mp_vision.HandLandmarkerOptions:
    return mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.42,
    )


def enrich_track_with_hands(
    video_path: Path,
    shot: Shot,
    track: CharacterTrack,
    hand_model_path: Path,
    *,
    fps: float = 30.0,
    stride: int = 1,
) -> CharacterTrack:
    """Detecta manos de alta confianza sin alterar `track.pose_2d` (cero saltos en brazos)."""
    n = track.frame_count
    if n == 0 or not hand_model_path.is_file():
        return track

    lw = np.zeros((n, HAND_LANDMARK_COUNT, 3), dtype=np.float32)
    li = np.zeros((n, HAND_LANDMARK_COUNT, 2), dtype=np.float32)
    lo = np.full((n,), 0.5, dtype=np.float32)
    lv = np.zeros((n,), dtype=np.bool_)

    rw = np.zeros((n, HAND_LANDMARK_COUNT, 3), dtype=np.float32)
    ri = np.zeros((n, HAND_LANDMARK_COUNT, 2), dtype=np.float32)
    ro = np.full((n,), 0.5, dtype=np.float32)
    rv = np.zeros((n,), dtype=np.bool_)

    step = max(1, int(stride))
    ms_per_frame = 1000.0 / max(1.0, float(fps))
    last_ts = {"left": -1, "right": -1}

    with (
        mp_vision.HandLandmarker.create_from_options(_make_video_hand_options(hand_model_path)) as det_l,
        mp_vision.HandLandmarker.create_from_options(_make_video_hand_options(hand_model_path)) as det_r,
        VideoFrameReader(video_path) as reader,
    ):
        for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
            local_i = frame_idx - shot.start_frame
            if local_i < 0 or local_i >= n or not track.valid[local_i]:
                continue
            if local_i % step != 0 and local_i != n - 1:
                continue

            h, w = rgb.shape[:2]
            p_frame = track.pose_2d[local_i]
            base_ts = int(round(local_i * ms_per_frame))

            for side, det, el_i, wr_i, out_w, out_i, out_o, out_v in (
                ("left", det_l, LEFT_ELBOW, LEFT_WRIST, lw, li, lo, lv),
                ("right", det_r, RIGHT_ELBOW, RIGHT_WRIST, rw, ri, ro, rv),
            ):
                roi_info = _hand_roi_pixels(p_frame, el_i, wr_i, w, h)
                if roi_info is None:
                    continue
                x0, y0, x1, y1, fa_len = roi_info
                crop = _prepare_hand_crop(rgb, (x0, y0, x1, y1))
                ts_ms = max(last_ts[side] + 1, base_ts)
                last_ts[side] = ts_ms
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
                res = det.detect_for_video(mp_img, ts_ms)
                picked = _pick_hand_in_crop(
                    res,
                    side,
                    p_frame[el_i],
                    p_frame[wr_i],
                    (x0, y0, x1, y1),
                    fa_len,
                    w,
                    h,
                )
                if picked is None:
                    continue
                w_arr, i_arr, opn = picked
                out_w[local_i] = w_arr
                out_i[local_i] = i_arr
                out_o[local_i] = opn
                out_v[local_i] = True

    lw, li, lo, lv = _interpolate_and_smooth_hand(lw, li, lo, lv, max_gap=8, radius=3, min_run=4)
    rw, ri, ro, rv = _interpolate_and_smooth_hand(rw, ri, ro, rv, max_gap=8, radius=3, min_run=4)

    # Importante: devolver `track.pose_2d` intacto (ya suavizado por RTMPose) para no introducir
    # saltos de muñeca en el brazo cuando HandLandmarker entra o sale.
    return CharacterTrack(
        target_id=track.target_id,
        shot_index=track.shot_index,
        start_frame=track.start_frame,
        end_frame=track.end_frame,
        pose_2d=track.pose_2d,
        boxes=track.boxes,
        mouth_open=track.mouth_open,
        valid=track.valid,
        pose_depth=track.pose_depth,
        left_hand_world=lw,
        left_hand_image=li,
        left_hand_openness=lo,
        left_hand_valid=lv,
        right_hand_world=rw,
        right_hand_image=ri,
        right_hand_openness=ro,
        right_hand_valid=rv,
    )
