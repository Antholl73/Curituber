"""Vistas de un personaje (frente, espalda y perfiles) reconocidas por su pose."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from curituber.avatar.pose_points import MIN_CONFIDENCE, Box
from curituber.core.topology import (
    LEFT_EAR,
    LEFT_HIP,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_EAR,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)

# Separación de hombros, en torsos, a partir de la cual se ve de frente o de espaldas.
_FACING_SPAN = 0.45
# Altura aproximada del torso respecto a la figura cuando la pose no ve caderas humanas.
_FALLBACK_TORSO_HEIGHT = 0.33


@dataclass(frozen=True)
class CharacterView:
    """Personaje recortado desde un punto de vista."""

    rgba: np.ndarray  # (H, W, 4) uint8 recortado y limpio
    alpha: np.ndarray  # (H, W) float32 [0..1]
    pose_keypoints: np.ndarray | None  # (33, 3) float32 (x, y, confianza) en [0..1] del recorte
    crop_box: Box  # Recorte (x, y, ancho, alto) sobre la imagen original

    def mirrored(self) -> CharacterView:
        """Vista reflejada; los nombres izquierda/derecha siguen siendo los del personaje."""
        pose = self.pose_keypoints
        if pose is not None:
            pose = pose.copy()
            pose[:, 0] = 1.0 - pose[:, 0]
        return replace(
            self, rgba=self.rgba[:, ::-1], alpha=self.alpha[:, ::-1], pose_keypoints=pose
        )


@dataclass(frozen=True)
class CharacterViews:
    """Vistas alineadas con la frontal, listas para dar volumen y color.

    `back` está reflejada, como si se viera a través del personaje, y los perfiles miran
    siempre a la derecha: así x crece hacia su izquierda y hacia delante, respectivamente.
    """

    front: CharacterView
    back: CharacterView | None = None
    left: CharacterView | None = None
    right: CharacterView | None = None

    @property
    def sides(self) -> tuple[CharacterView, ...]:
        return tuple(view for view in (self.left, self.right) if view is not None)

    @property
    def count(self) -> int:
        return 1 + (self.back is not None) + len(self.sides)


def view_kind(pose: np.ndarray | None, shape: tuple[int, int]) -> str | None:
    """'front', 'back', 'left' o 'right' (el costado del personaje que se ve)."""
    if pose is None or pose[[LEFT_SHOULDER, RIGHT_SHOULDER], 2].min() < MIN_CONFIDENCE:
        return None
    h, w = shape
    xy = pose[:, :2] * (w, h)
    shoulders = 0.5 * (xy[LEFT_SHOULDER] + xy[RIGHT_SHOULDER])
    if pose[[LEFT_HIP, RIGHT_HIP], 2].min() >= MIN_CONFIDENCE:
        torso = float(np.hypot(*(0.5 * (xy[LEFT_HIP] + xy[RIGHT_HIP]) - shoulders)))
    else:
        torso = _FALLBACK_TORSO_HEIGHT * h
    span = (xy[LEFT_SHOULDER, 0] - xy[RIGHT_SHOULDER, 0]) / max(1.0, torso)
    if abs(span) >= _FACING_SPAN:
        return "front" if span > 0 else "back"
    ears_seen = [xy[i, 0] for i in (LEFT_EAR, RIGHT_EAR) if pose[i, 2] >= MIN_CONFIDENCE]
    if pose[NOSE, 2] < MIN_CONFIDENCE or not ears_seen:
        return None
    return "left" if xy[NOSE, 0] < float(np.mean(ears_seen)) else "right"


def align_views(found: dict[str, CharacterView]) -> CharacterViews:
    """Agrupa las vistas según su tipo (`view_kind`) y las orienta igual que la frontal."""
    back, left = found.get("back"), found.get("left")
    return CharacterViews(
        front=found["front"],
        back=back.mirrored() if back is not None else None,
        left=left.mirrored() if left is not None else None,
        right=found.get("right"),
    )
