"""Movimiento de boca por personaje leído del propio video con MediaPipe FaceLandmarker.

Cada personaje mueve la boca solo cuando su boca se mueve en el video: se recorta su cabeza
(con la pose 2D ya calculada), se buscan los 478 puntos de su cara y se mide la apertura.
Un sonido de fondo no abre nada, y dos personajes hablan cada uno a su ritmo.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise
import math
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from curituber.core.topology import (
    LEFT_EAR,
    LEFT_EYE,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_EAR,
    RIGHT_EYE,
    RIGHT_SHOULDER,
)
from curituber.tracking.mouth import (
    LM_MOUTH_LEFT_INNER,
    LM_MOUTH_RIGHT_INNER,
    LM_NOSE_TIP,
    mouth_openness,
)
from curituber.video.contracts import CharacterTrack, Shot
from curituber.video.io import VideoFrameReader

_KEY_CONF_MIN = 0.25
# Lado del recorte, en tamaños de cabeza: primero ajustado y, si no sale cara, con más contexto
# (el detector de MediaPipe falla con caras borrosas que llenan el recorte).
_CROP_CASCADE = (2.4, 4.0)
_CROP_MIN_PX, _CROP_MAX_PX = 320, 512
# La nariz de la cara hallada debe caer cerca de la nariz de la pose (si no, es otra persona).
_NOSE_MAX_DIST = 0.45  # en tamaños de cabeza
_MIN_MOUTH_PX = 7.0  # Boca más estrecha en el video: demasiado pequeña para leerla bien
_MAX_GAP_FILL = 4  # frames sin cara que se rellenan uniendo los vecinos
_REST_MIN_FRAMES = 15
_REST_MAX = 0.25


def _head_square(pose_frame: np.ndarray, w: int, h: int) -> tuple[float, float, float] | None:
    """`(cx, cy, tamaño_cabeza)` en píxeles a partir de nariz, ojos, orejas y hombros."""
    pts: dict[int, np.ndarray] = {}
    for idx in (NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER):
        if float(pose_frame[idx, 2]) >= _KEY_CONF_MIN:
            pts[idx] = np.array([float(pose_frame[idx, 0]) * w, float(pose_frame[idx, 1]) * h])
    if NOSE not in pts:
        return None
    sizes: list[float] = []
    if LEFT_EAR in pts and RIGHT_EAR in pts:
        sizes.append(float(np.linalg.norm(pts[LEFT_EAR] - pts[RIGHT_EAR])))
    if LEFT_EYE in pts and RIGHT_EYE in pts:
        sizes.append(2.4 * float(np.linalg.norm(pts[LEFT_EYE] - pts[RIGHT_EYE])))
    if LEFT_SHOULDER in pts and RIGHT_SHOULDER in pts:
        sizes.append(0.5 * float(np.linalg.norm(pts[LEFT_SHOULDER] - pts[RIGHT_SHOULDER])))
        mid = 0.5 * (pts[LEFT_SHOULDER] + pts[RIGHT_SHOULDER])
        sizes.append(0.75 * float(np.linalg.norm(mid - pts[NOSE])))
    if not sizes:
        return None
    nose = pts[NOSE]
    return float(nose[0]), float(nose[1]), max(12.0, max(sizes))


def _square_crop(rgb: np.ndarray, x0: float, y0: float, side: float, size: int) -> np.ndarray:
    """Recorte cuadrado `[x0, x0+side] × [y0, y0+side]` reescalado a `size` (bordes repetidos)."""
    k = size / max(1.0, side)
    warp = np.array([[k, 0.0, -x0 * k], [0.0, k, -y0 * k]], dtype=np.float32)
    flags = cv2.INTER_AREA if k < 1.0 else cv2.INTER_CUBIC
    crop = cv2.warpAffine(rgb, warp, (size, size), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(crop)


def smooth_mouth_series(raw: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Une huecos cortos, cierra la boca en reposo del personaje y suaviza sin retrasar."""
    n = int(raw.shape[0])
    out = np.where(seen, raw, 0.0).astype(np.float32)
    if n == 0 or not seen.any():
        return np.zeros((n,), dtype=np.float32)

    # Su boca en reposo cuenta como cerrada (labios algo separados o caras pequeñas con ruido).
    if int(seen.sum()) >= _REST_MIN_FRAMES:
        rest = min(_REST_MAX, float(np.percentile(raw[seen], 10)))
        if rest > 0.0:
            out = np.where(seen, np.clip((out - rest) / (1.0 - rest), 0.0, 1.0), 0.0).astype(np.float32)

    # Huecos breves (parpadeo del detector, mano que pasa): interpolar entre los vecinos vistos.
    idx = np.flatnonzero(seen)
    for a, b in pairwise(idx):
        gap = int(b - a - 1)
        if 0 < gap <= _MAX_GAP_FILL:
            t = np.arange(1, gap + 1, dtype=np.float32) / (gap + 1)
            out[a + 1 : b] = (1.0 - t) * out[a] + t * out[b]

    # Mediana de 3 (quita picos de un solo frame) y media ponderada 1-2-1 centrada (sin retraso).
    if n >= 3:
        padded = np.pad(out, 1, mode="edge")
        med = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
        padded = np.pad(med, 1, mode="edge")
        out = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _pick_face(
    result: mp_vision.FaceLandmarkerResult,
    origin: tuple[float, float],
    side: float,
    nose_px: tuple[float, float],
    head_px: float,
) -> int | None:
    """Índice de la cara cuya nariz cae más cerca de la nariz del personaje (o None)."""
    best: tuple[float, int] | None = None
    for k, lms in enumerate(result.face_landmarks or []):
        if len(lms) <= LM_MOUTH_RIGHT_INNER:
            continue
        nx = origin[0] + float(lms[LM_NOSE_TIP].x) * side
        ny = origin[1] + float(lms[LM_NOSE_TIP].y) * side
        dist = math.hypot(nx - nose_px[0], ny - nose_px[1]) / head_px
        if dist <= _NOSE_MAX_DIST and (best is None or dist < best[0]):
            best = (dist, k)
    return None if best is None else best[1]


def _read_mouth(
    detector: mp_vision.FaceLandmarker, rgb: np.ndarray, pose_frame: np.ndarray
) -> float | None:
    """Apertura de la boca del personaje en este frame; None si no se le ve la cara."""
    h, w = rgb.shape[:2]
    head = _head_square(pose_frame, w, h)
    if head is None:
        return None
    cx, cy, head_px = head
    for mult in _CROP_CASCADE:
        side = head_px * mult
        size = int(np.clip(side, _CROP_MIN_PX, _CROP_MAX_PX))
        x0, y0 = cx - 0.5 * side, cy - 0.5 * side
        crop = _square_crop(rgb, x0, y0, side, size)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        k = _pick_face(res, (x0, y0), side, (cx, cy), head_px)
        if k is None:
            continue
        lms = res.face_landmarks[k]
        # x, y, z normalizados al recorte cuadrado: z usa la escala de x, así que sirven en 3D.
        pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        mouth_px = float(np.linalg.norm(pts[LM_MOUTH_LEFT_INNER, :2] - pts[LM_MOUTH_RIGHT_INNER, :2])) * side
        if mouth_px < _MIN_MOUTH_PX:
            return None
        shapes = {c.category_name: float(c.score) for c in res.face_blendshapes[k]} if res.face_blendshapes else {}
        return mouth_openness(pts, shapes)
    return None


def _make_detector(face_model_path: Path) -> mp_vision.FaceLandmarker:
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,  # El recorte cambia cada frame: sin seguimiento
        num_faces=3,  # Con varias caras en el recorte se elige la del personaje
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
        output_face_blendshapes=True,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts)


def enrich_track_with_mouth(
    video_path: Path,
    shot: Shot,
    track: CharacterTrack,
    face_model_path: Path,
    *,
    on_progress: Callable[[float], None] | None = None,
) -> CharacterTrack:
    """Devuelve `track` con `mouth_open` leído de la cara del personaje en cada frame.

    Sin cara visible (de espaldas, muy pequeño, tapado o un dibujo que MediaPipe no reconoce)
    la boca queda cerrada. `on_progress(fracción)` informa del avance dentro del plano.
    """
    n = track.frame_count
    raw = np.zeros((n,), dtype=np.float32)
    seen = np.zeros((n,), dtype=np.bool_)
    if n == 0 or not face_model_path.is_file():
        return replace(track, mouth_open=raw)

    detector = _make_detector(face_model_path)
    try:
        with VideoFrameReader(video_path) as reader:
            for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
                i = frame_idx - shot.start_frame
                if i < 0 or i >= n:
                    continue
                if track.valid[i]:
                    val = _read_mouth(detector, rgb, track.pose_2d[i])
                    if val is not None:
                        raw[i] = val
                        seen[i] = True
                if on_progress is not None and i % 10 == 0:
                    on_progress((i + 1) / n)
    finally:
        detector.close()
    return replace(track, mouth_open=smooth_mouth_series(raw, seen))
