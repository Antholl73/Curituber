"""Detección geométrica ligera de oclusión cruzada (mano tapando cara o boca)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from curituber.core.topology import LEFT_EAR, NOSE, RIGHT_EAR

# Puntos representativos de la mano en [0..1]: muñeca, nudillos y puntas.
_HAND_CHECK_INDICES = (0, 4, 5, 8, 9, 12, 13, 16, 17, 20)
# Landmarks exteriores de los labios en FaceLandmarker (comisuras, labio superior e inferior).
_MOUTH_ANCHOR_INDICES = (61, 291, 0, 17)


@dataclass(frozen=True)
class OcclusionState:
    """Indica si alguna mano está cubriendo la cara o la boca."""

    hand_over_face: bool
    hand_over_mouth: bool


def _hand_overlaps_ellipse(
    hand_image: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
) -> bool:
    if rx <= 1e-4 or ry <= 1e-4:
        return False
    for idx in _HAND_CHECK_INDICES:
        dx = (float(hand_image[idx, 0]) - cx) / rx
        dy = (float(hand_image[idx, 1]) - cy) / ry
        if dx * dx + dy * dy <= 1.0:
            return True
    return False


class OcclusionDetector:
    """Detecta en 2D si una mano invade la región facial o la zona de la boca."""

    def __init__(self, face_memory_s: float = 1.5) -> None:
        self._face_memory_s = float(face_memory_s)
        self._last_face_box: tuple[float, float, float, float] | None = None
        self._last_mouth_box: tuple[float, float, float, float] | None = None
        self._last_ts: float = -1e9

    def reset(self) -> None:
        self._last_face_box = None
        self._last_mouth_box = None
        self._last_ts = -1e9

    def update(
        self,
        *,
        timestamp_s: float,
        face_detected: bool,
        face_image: np.ndarray,
        pose_detected: bool,
        pose_image: np.ndarray,
        pose_visibility: np.ndarray,
        left_hand_detected: bool,
        left_hand_image: np.ndarray,
        right_hand_detected: bool,
        right_hand_image: np.ndarray,
    ) -> OcclusionState:
        if face_detected:
            pts = face_image[:468]
            x_min = float(np.min(pts[:, 0]))
            x_max = float(np.max(pts[:, 0]))
            y_min = float(np.min(pts[:, 1]))
            y_max = float(np.max(pts[:, 1]))
            fw = max(0.05, x_max - x_min)
            fh = max(0.06, y_max - y_min)
            fcx = 0.5 * (x_min + x_max)
            fcy = 0.5 * (y_min + y_max)
            self._last_face_box = (fcx, fcy, fw * 0.60, fh * 0.58)

            mcx = float(np.mean(face_image[list(_MOUTH_ANCHOR_INDICES), 0]))
            mcy = float(np.mean(face_image[list(_MOUTH_ANCHOR_INDICES), 1]))
            mw = abs(float(face_image[291, 0]) - float(face_image[61, 0]))
            mrx = max(0.035, mw * 1.15, fw * 0.28)
            mry = max(0.035, fh * 0.24)
            self._last_mouth_box = (mcx, mcy, mrx, mry)
            self._last_ts = float(timestamp_s)

        face_box = self._last_face_box
        mouth_box = self._last_mouth_box

        if not face_detected and (timestamp_s - self._last_ts) > self._face_memory_s:
            face_box = None
            mouth_box = None

        # Respaldo aproximado con Pose (nariz/orejas) si FaceLandmarker aún no ha captado la cara.
        if face_box is None and pose_detected and float(pose_visibility[NOSE]) >= 0.4:
            nx, ny = float(pose_image[NOSE, 0]), float(pose_image[NOSE, 1])
            if float(pose_visibility[LEFT_EAR]) >= 0.3 and float(pose_visibility[RIGHT_EAR]) >= 0.3:
                ear_span = abs(float(pose_image[LEFT_EAR, 0]) - float(pose_image[RIGHT_EAR, 0]))
            else:
                ear_span = 0.12
            rx = max(0.06, ear_span * 0.85)
            ry = max(0.08, ear_span * 1.05)
            face_box = (nx, ny, rx, ry)
            mouth_box = (nx, ny + ry * 0.35, rx * 0.6, ry * 0.4)

        over_face = False
        over_mouth = False
        for det, hand_img in (
            (left_hand_detected, left_hand_image),
            (right_hand_detected, right_hand_image),
        ):
            if not det:
                continue
            if face_box is not None and _hand_overlaps_ellipse(hand_img, *face_box):
                over_face = True
            if mouth_box is not None and _hand_overlaps_ellipse(hand_img, *mouth_box):
                over_mouth = True

        return OcclusionState(
            hand_over_face=over_face or over_mouth,
            hand_over_mouth=over_mouth,
        )
