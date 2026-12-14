"""Ojos y boca de una cara con MediaPipe FaceLandmarker (modo IMAGE, `face_landmarker.task`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from curituber.avatar.landmarks import CharacterLayout

# Índices del contorno de cada rasgo en MediaPipe FaceLandmarker (478 puntos).
_MP_MOUTH = (61, 291, 13, 14, 0, 17, 78, 308, 82, 312, 87, 317)
_MP_EYE_IMAGE_LEFT = (33, 133, 246, 161, 160, 159, 158, 157, 173, 7, 163, 144, 145, 153, 154, 155)
_MP_EYE_IMAGE_RIGHT = (
    362,
    263,
    398,
    384,
    385,
    386,
    387,
    388,
    466,
    382,
    381,
    380,
    374,
    373,
    390,
    249,
)

Box2 = tuple[tuple[float, float], tuple[float, float]]  # (centro, medio tamaño) en fracciones


@dataclass(frozen=True)
class LandmarkBoxes:
    """Recuadros hallados; `None` si ese rasgo cae fuera del personaje o no se vio."""

    mouth: Box2 | None
    eye_image_left: Box2 | None  # El que queda a la izquierda de la imagen (derecho del personaje)
    eye_image_right: Box2 | None


def _head_crop_box(layout: CharacterLayout, h: int, w: int) -> tuple[int, int, int, int]:
    """Caja en píxeles `(x0, y0, x1, y1)` centrada en la cabeza con margen suave."""
    head_h = max(0.06, layout.chin_y - layout.head_top_y)
    sh_span = max(0.08, abs(layout.sh_l[0] - layout.sh_r[0]))
    cx = layout.nose_xy[0]
    cy = 0.5 * (layout.head_top_y + layout.chin_y)
    half_y = 0.68 * head_h
    half_x = max(0.55 * sh_span, half_y / max(0.3, layout.aspect_w_over_h))
    x0 = max(0, round((cx - half_x) * w))
    x1 = min(w, round((cx + half_x) * w))
    y0 = max(0, round((cy - half_y) * h))
    y1 = min(h, round((cy + half_y) * h))
    return x0, y0, max(x0 + 8, x1), max(y0 + 8, y1)


def _mp_box(
    lms: list,
    indices: tuple[int, ...],
    crop: tuple[int, int, int, int],
    w: int,
    h: int,
    *,
    grow: tuple[float, float] = (0.55, 0.65),
    floor: tuple[float, float] = (0.009, 0.006),
) -> Box2:
    """Recuadro de los puntos `indices`: su caja, agrandada por `grow` y con mínimo `floor`."""
    x0, y0, x1, y1 = crop
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    us = [(x0 + float(lms[i].x) * cw) / max(1, w) for i in indices]
    vs = [(y0 + float(lms[i].y) * ch) / max(1, h) for i in indices]
    cx, cy = 0.5 * (min(us) + max(us)), 0.5 * (min(vs) + max(vs))
    rx = max(floor[0], grow[0] * (max(us) - min(us)))
    ry = max(floor[1], grow[1] * (max(vs) - min(vs)))
    return (float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0))), (rx, ry)


def _eye_box(lms: list, indices: tuple[int, ...], crop: tuple[int, int, int, int], w: int, h: int):
    """Ojo: la abertura entre los párpados (su contorno, apenas holgado), nunca más plana que 3:1.

    El shader junta los bordes de este recuadro al parpadear: lo que queda fuera (pestañas, piel)
    es el párpado que se estira.
    """
    (cx, cy), (rx, ry) = _mp_box(lms, indices, crop, w, h, grow=(0.55, 0.56), floor=(0.005, 0.0025))
    return (cx, cy), (rx, max(ry, 0.33 * rx * w / max(1, h)))


def _inside(alpha: np.ndarray, box: Box2 | None) -> Box2 | None:
    """El recuadro solo vale si su centro cae sobre el personaje."""
    if box is None:
        return None
    h, w = alpha.shape
    px = int(np.clip(round(box[0][0] * (w - 1)), 0, w - 1))
    py = int(np.clip(round(box[0][1] * (h - 1)), 0, h - 1))
    return box if float(alpha[py, px]) >= 0.35 else None


def run_mediapipe_face(
    rgb: np.ndarray,
    alpha: np.ndarray,
    layout: CharacterLayout,
    face_model_path: Path | None,
) -> LandmarkBoxes | None:
    """Ejecuta FaceLandmarker sobre el recorte de la cabeza; None si no hay cara reconocible."""
    if face_model_path is None or not face_model_path.is_file():
        return None
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = _head_crop_box(layout, h, w)
    crop_rgb = rgb[y0:y1, x0:x1]
    if crop_rgb.size == 0:
        return None

    ch, cw = crop_rgb.shape[:2]
    scale = max(1.0, 256.0 / max(1, min(ch, cw)))
    if scale > 1.05:
        img_in = cv2.resize(
            crop_rgb,
            (round(cw * scale), round(ch * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        img_in = np.ascontiguousarray(crop_rgb)

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
    )
    with mp_vision.FaceLandmarker.create_from_options(opts) as detector:
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_in))

    if not res.face_landmarks or len(res.face_landmarks[0]) < 400:
        return None
    lms, crop = res.face_landmarks[0], (x0, y0, x1, y1)
    mouth = _mp_box(lms, _MP_MOUTH, crop, w, h)
    eyes = [_eye_box(lms, ids, crop, w, h) for ids in (_MP_EYE_IMAGE_LEFT, _MP_EYE_IMAGE_RIGHT)]
    found = LandmarkBoxes(_inside(alpha, mouth), _inside(alpha, eyes[0]), _inside(alpha, eyes[1]))
    # Sin boca válida se descarta todo: la cara no está donde cree el detector.
    return found if found.mouth is not None else None
