"""Pose 2D de la imagen de referencia con RTMPose entrenado en dibujos y fotos (Human-Art)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from curituber.avatar.onnx_runner import run_once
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

_IN_W, _IN_H = 192, 256
_BOX_PADDING = 1.25
_SIMCC_RATIO = 2.0
_BACKDROP = 255  # Fondo liso con el que se entrena/valida mejor el recorte
_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

# Orden COCO-17 de RTMPose -> índices del layout de 33 puntos que usa el resto del proyecto.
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
_LIMB_BONES = (
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
)
_BONES = (
    (LEFT_EAR, RIGHT_EAR),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_SHOULDER, RIGHT_HIP),
    (RIGHT_SHOULDER, LEFT_HIP),
    *_LIMB_BONES,
)
_FACE = (NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR)
_COCO_MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def _crop_transform(alpha: np.ndarray) -> np.ndarray:
    """Matriz 2x3 que lleva la silueta, con margen, al tamaño de entrada del modelo."""
    ys, xs = np.where(alpha > 0.35)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    box_w, box_h = (x1 - x0 + 1) * _BOX_PADDING, (y1 - y0 + 1) * _BOX_PADDING
    scale = min(_IN_W / box_w, _IN_H / box_h)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return np.array(
        [[scale, 0.0, 0.5 * _IN_W - cx * scale], [0.0, scale, 0.5 * _IN_H - cy * scale]],
        dtype=np.float32,
    )


def _average_with_mirror(
    scores: np.ndarray, mirrored: np.ndarray, *, flip_axis: bool
) -> np.ndarray:
    """Promedia la predicción normal con la de la imagen reflejada (más estable en dibujos)."""
    other = mirrored[_COCO_MIRROR]
    if flip_axis:
        other = np.roll(other[:, ::-1], -1, axis=1)
    return 0.5 * (scores + other)


def estimate_reference_pose(
    rgb: np.ndarray,
    alpha: np.ndarray,
    model_path: Path,
) -> np.ndarray | None:
    """Devuelve (33, 3) con (x, y, confianza) en [0..1] del recorte, o None sin silueta."""
    if not np.any(alpha > 0.35):
        return None
    h, w = alpha.shape
    flat = rgb * alpha[:, :, None] + _BACKDROP * (1.0 - alpha[:, :, None])
    warp = _crop_transform(alpha)
    crop = cv2.warpAffine(
        flat.astype(np.uint8),
        warp,
        (_IN_W, _IN_H),
        flags=cv2.INTER_AREA if warp[0, 0] < 1.0 else cv2.INTER_LINEAR,
        borderValue=(_BACKDROP, _BACKDROP, _BACKDROP),
    )
    batch = np.stack([crop, crop[:, ::-1]]).astype(np.float32)
    tensor = np.transpose((batch - _MEAN) / _STD, (0, 3, 1, 2))
    # Modelo pequeño: en CPU tarda menos que inicializar CUDA.
    simcc_x, simcc_y = run_once(model_path, tensor, prefer_gpu=False)

    score_x = _average_with_mirror(simcc_x[0], simcc_x[1], flip_axis=True)
    score_y = _average_with_mirror(simcc_y[0], simcc_y[1], flip_axis=False)
    crop_xy = np.stack([score_x.argmax(1), score_y.argmax(1)], axis=1) / _SIMCC_RATIO
    image_xy = (crop_xy - warp[:, 2]) / warp[0, 0]
    confidence = np.minimum(score_x.max(1), score_y.max(1))

    points = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    for coco, idx in enumerate(_COCO_TO_POSE):
        points[idx, :2] = np.clip(image_xy[coco] / (max(1, w), max(1, h)), 0.0, 1.0)
        points[idx, 2] = float(np.clip(confidence[coco], 0.0, 1.0))
    return points


def head_box(points: np.ndarray | None, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Rectángulo (x0, y0, x1, y1) en píxeles que ocupa la cabeza; None si no se ve la cara.

    Va desde arriba de la imagen hasta el hombro más alto y, a lo ancho, cubre la cara con un
    margen igual a lo que hay de la cara a los hombros, que es del orden del ancho de la cabeza.
    """
    if points is None:
        return None
    face = points[list(_FACE)]
    face = face[face[:, 2] >= MIN_CONFIDENCE]
    shoulders = points[[LEFT_SHOULDER, RIGHT_SHOULDER]]
    shoulders = shoulders[shoulders[:, 2] >= MIN_CONFIDENCE]
    if not len(face) or not len(shoulders):
        return None
    h, w = shape
    neck_y = float(shoulders[:, 1].min()) * h
    margin = neck_y - float(face[:, 1].mean()) * h
    if margin <= 0.0:
        return None  # Cara por debajo de los hombros: pose mal detectada
    x0 = int(max(0.0, float(face[:, 0].min()) * w - margin))
    x1 = int(min(float(w), float(face[:, 0].max()) * w + margin + 1.0))
    return x0, 0, x1, int(neck_y)


def bone_pixels(points: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """Píxeles (n, 2) en (x, y) por los que pasan tronco, cabeza y extremidades detectadas."""
    h, w = shape
    samples = [np.zeros((0, 2))]
    if points is not None:
        t = np.linspace(0.0, 1.0, 64)[:, None]
        for a, b in _BONES:
            if min(points[a, 2], points[b, 2]) >= MIN_CONFIDENCE:
                samples.append(points[a, :2] + t * (points[b, :2] - points[a, :2]))
    pixels = np.rint(np.concatenate(samples) * (w - 1, h - 1)).astype(int)
    return np.clip(pixels, 0, (w - 1, h - 1))


def limb_segments(
    points: np.ndarray | None, shape: tuple[int, int]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Huesos de brazos y piernas detectados, como (inicio, fin) en píxeles (x, y)."""
    if points is None:
        return []
    h, w = shape
    scale = np.array([w - 1, h - 1], dtype=np.float64)
    return [
        (points[a, :2] * scale, points[b, :2] * scale)
        for a, b in _LIMB_BONES
        if min(points[a, 2], points[b, 2]) >= MIN_CONFIDENCE
    ]
