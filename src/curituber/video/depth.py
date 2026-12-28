"""Estimación monocular de profundidad por articulación (Depth Anything V2 Small ONNX)."""

from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from curituber.avatar.onnx_runner import _select_providers
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.video.contracts import CharacterTrack, Shot
from curituber.video.io import VideoFrameReader

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_CONF_MIN = 0.22
_TRACKED_JOINTS = (
    NOSE,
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


class DepthV2Session:
    """Sesión persistente de Depth Anything V2 Small (`depth_anything_v2_vits.onnx`)."""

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
        self._input_name = self._session.get_inputs()[0].name

    @property
    def is_using_gpu(self) -> bool:
        return bool(self._active_providers & {"CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"})

    def infer_raw(self, rgb: np.ndarray, *, input_size: int = 252) -> np.ndarray:
        """Devuelve mapa de profundidad relativa `(input_size, input_size)` (mayor = más cerca)."""
        if self._session is None:
            raise RuntimeError("Sesión DepthV2Session ya cerrada")
        sz = max(70, (int(input_size) // 14) * 14)
        resized = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        tensor = np.transpose((resized - _IMAGENET_MEAN) / _IMAGENET_STD, (2, 0, 1))[None, ...]
        out = np.squeeze(self._session.run(None, {self._input_name: tensor})[0])
        return np.asarray(out, dtype=np.float32)

    def close(self) -> None:
        if self._session is not None:
            self._session = None
            gc.collect()


def _character_depth_crop(
    box_norm: np.ndarray, width: int, height: int
) -> tuple[int, int, int, int]:
    """Recorte con contexto amplio alrededor del personaje para maximizar resolución de brazos."""
    bw = float(box_norm[2]) - float(box_norm[0])
    bh = float(box_norm[3]) - float(box_norm[1])
    if bw < 0.04 or bh < 0.06:
        return 0, 0, width, height
    cx = 0.5 * (float(box_norm[0]) + float(box_norm[2]))
    cy = 0.5 * (float(box_norm[1]) + float(box_norm[3]))
    half_w = max(bw * 0.78, bh * 0.45)
    half_h = bh * 0.72
    x0 = max(0, int(round((cx - half_w) * width)))
    x1 = min(width, int(round((cx + half_w) * width)))
    y0 = max(0, int(round((cy - half_h) * height)))
    y1 = min(height, int(round((cy + half_h) * height)))
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return 0, 0, width, height
    if ((x1 - x0) * (y1 - y0)) >= 0.85 * width * height:
        return 0, 0, width, height
    return x0, y0, x1, y1


def _sample_joint_foreground_depth(dmap: np.ndarray, u: float, v: float, radius: int = 3) -> float:
    """Muestrea el percentil 75 de una ventana `7×7` para ignorar fugas hacia el cielo/fondo."""
    dh, dw = dmap.shape[:2]
    px = int(np.clip(round(u * (dw - 1)), 0, dw - 1))
    py = int(np.clip(round(v * (dh - 1)), 0, dh - 1))
    patch = dmap[max(0, py - radius) : min(dh, py + radius + 1), max(0, px - radius) : min(dw, px + radius + 1)]
    return float(np.percentile(patch, 75.0))


def sample_relative_pose_depth(
    dmap: np.ndarray,
    pose_frame: np.ndarray,
    crop_px: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula profundidad relativa al torso por articulación (`>0` más cerca, `<0` más lejos)."""
    rel = np.zeros((POSE_LANDMARK_COUNT,), dtype=np.float32)
    ok = np.zeros((POSE_LANDMARK_COUNT,), dtype=np.bool_)
    x0, y0, x1, y1 = crop_px
    cw = max(1.0, float(x1 - x0))
    ch = max(1.0, float(y1 - y0))

    raw_vals: dict[int, float] = {}
    for idx in _TRACKED_JOINTS:
        if float(pose_frame[idx, 2]) < _CONF_MIN:
            continue
        u_c = (float(pose_frame[idx, 0]) * width - x0) / cw
        v_c = (float(pose_frame[idx, 1]) * height - y0) / ch
        if -0.02 <= u_c <= 1.02 and -0.02 <= v_c <= 1.02:
            raw_vals[idx] = _sample_joint_foreground_depth(dmap, u_c, v_c)

    if LEFT_SHOULDER in raw_vals and RIGHT_SHOULDER in raw_vals:
        ref = 0.5 * (raw_vals[LEFT_SHOULDER] + raw_vals[RIGHT_SHOULDER])
    else:
        torso = [raw_vals[k] for k in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, NOSE) if k in raw_vals]
        if not torso:
            return rel, ok
        ref = float(np.median(torso))

    crop_span = max(1e-3, float(np.percentile(dmap, 98.0) - np.percentile(dmap, 5.0)))
    fg_vals = [v for v in raw_vals.values() if v >= ref - 0.55 * crop_span]
    joint_span = (
        float(np.percentile(fg_vals, 95.0) - np.percentile(fg_vals, 5.0)) if len(fg_vals) >= 4 else 0.0
    )
    # Normalización invariante al desplazamiento y al fondo lejano/cercano.
    span = max(joint_span, 0.22 * crop_span, 1e-3)

    for idx, val in raw_vals.items():
        r = (val - ref) / span
        # Descartar lecturas que cayeron por completo en el fondo lejano.
        if r < -1.35:
            continue
        rel[idx] = float(np.clip(r, -0.85, 0.85))
        ok[idx] = True
    return rel, ok


def _interpolate_and_smooth_depth(
    depth: np.ndarray,
    sampled: np.ndarray,
    valid: np.ndarray,
    *,
    max_gap: int = 12,
    radius: int = 3,
) -> np.ndarray:
    """Interpola entre pasos de muestreo (`stride`) y suaviza bidireccionalmente sin desfase."""
    n = depth.shape[0]
    out = depth.copy()
    mask = sampled.copy()

    for j in _TRACKED_JOINTS:
        m = mask[:, j]
        v = out[:, j]
        i = 0
        while i < n:
            if m[i]:
                i += 1
                continue
            start = i
            while i < n and not m[i]:
                i += 1
            end = i
            gap = end - start
            if start > 0 and end < n and gap <= max_gap:
                a, b = float(v[start - 1]), float(v[end])
                for k in range(gap):
                    t = (k + 1) / (gap + 1)
                    v[start + k] = (1.0 - t) * a + t * b
                    m[start + k] = True
            elif start == 0 and end < n and gap <= max_gap:
                v[start:end] = v[end]
                m[start:end] = True
            elif start > 0 and end == n and gap <= max_gap:
                v[start:end] = v[start - 1]
                m[start:end] = True

    if n < 3 or radius <= 0:
        return out

    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(1.0, radius * 0.72)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)
    smoothed = np.zeros_like(out)

    for j in _TRACKED_JOINTS:
        m = mask[:, j] & valid
        for i in range(n):
            if not m[i]:
                continue
            lo = max(0, i - radius)
            hi = min(n, i + radius + 1)
            sub_w = weights[(lo - (i - radius)) : (hi - (i - radius))] * m[lo:hi].astype(np.float32)
            w_sum = float(sub_w.sum())
            if w_sum > 1e-6:
                smoothed[i, j] = float(np.dot(out[lo:hi, j], sub_w) / w_sum)
    return smoothed


def enrich_track_with_depth(
    video_path: Path,
    shot: Shot,
    track: CharacterTrack,
    depth_model_path: Path,
    *,
    stride: int = 3,
    input_size: int = 252,
    prefer_gpu: bool = True,
    session: DepthV2Session | None = None,
) -> CharacterTrack:
    """Añade profundidad relativa por articulación (`pose_depth`) usando Depth Anything V2 Small.

    `session` reutiliza una sesión ya abierta (no se cierra al terminar).
    """
    n = track.frame_count
    if n == 0 or not depth_model_path.is_file():
        return track

    step = max(1, int(stride))
    valid_idxs = np.where(track.valid)[0]
    if valid_idxs.size == 0:
        return track
    first_valid = int(valid_idxs[0])
    last_valid = int(valid_idxs[-1])

    depth = np.zeros((n, POSE_LANDMARK_COUNT), dtype=np.float32)
    sampled = np.zeros((n, POSE_LANDMARK_COUNT), dtype=np.bool_)

    own_session = session is None
    if session is None:
        session = DepthV2Session(depth_model_path, prefer_gpu=prefer_gpu)
    try:
        with VideoFrameReader(video_path) as reader:
            for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
                local_i = frame_idx - shot.start_frame
                if local_i < 0 or local_i >= n or not track.valid[local_i]:
                    continue
                if local_i != first_valid and local_i != last_valid and (local_i % step != 0):
                    continue
                h, w = rgb.shape[:2]
                x0, y0, x1, y1 = _character_depth_crop(track.boxes[local_i], w, h)
                dmap = session.infer_raw(rgb[y0:y1, x0:x1], input_size=input_size)
                rel, ok = sample_relative_pose_depth(dmap, track.pose_2d[local_i], (x0, y0, x1, y1), w, h)
                depth[local_i] = rel
                sampled[local_i] = ok
    finally:
        if own_session:
            session.close()

    pose_depth = _interpolate_and_smooth_depth(
        depth, sampled, track.valid, max_gap=max(12, step * 4), radius=3
    )
    return CharacterTrack(
        target_id=track.target_id,
        shot_index=track.shot_index,
        start_frame=track.start_frame,
        end_frame=track.end_frame,
        pose_2d=track.pose_2d,
        boxes=track.boxes,
        mouth_open=track.mouth_open,
        valid=track.valid,
        pose_depth=pose_depth,
        left_hand_world=track.left_hand_world,
        left_hand_image=track.left_hand_image,
        left_hand_openness=track.left_hand_openness,
        left_hand_valid=track.left_hand_valid,
        right_hand_world=track.right_hand_world,
        right_hand_image=track.right_hand_image,
        right_hand_openness=track.right_hand_openness,
        right_hand_valid=track.right_hand_valid,
    )
