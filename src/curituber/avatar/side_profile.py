"""Perfil del personaje: cuánto sobresale por delante y por detrás a cada altura."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from curituber.avatar.character_views import CharacterView
from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.pose_points import MIN_CONFIDENCE
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

_SOLID = 0.5
_ARM_RADIUS = 0.048  # Radio del brazo que se descarta, en alturas del personaje
_HAND_REACH = 0.85  # Prolongación de la mano tras la muñeca, en antebrazos
_SMOOTH = 0.004  # Suavizado del contorno, en alturas del personaje
_MIN_DEPTH_M = 0.015
_AXIS = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_KNEE, RIGHT_KNEE),
    (LEFT_ANKLE, RIGHT_ANKLE),
)
_ARM = ((LEFT_SHOULDER, RIGHT_SHOULDER), (LEFT_ELBOW, RIGHT_ELBOW), (LEFT_WRIST, RIGHT_WRIST))


def vertical_span(alpha: np.ndarray) -> tuple[float, float]:
    """Altura [0..1] de la primera y la última fila con dibujo."""
    rows = np.flatnonzero((alpha >= _SOLID).any(axis=1))
    h = alpha.shape[0]
    return rows[0] / h, (rows[-1] + 1) / h


def _midpoint(pose: np.ndarray, pair: tuple[int, int]) -> np.ndarray | None:
    """Punto medio de una articulación vista de lado: los dos costados casi coinciden."""
    seen = [pose[i, :2] for i in pair if pose[i, 2] >= MIN_CONFIDENCE]
    return np.mean(seen, axis=0) if seen else None


class SideProfile:
    """Perfil que mira a la derecha, medido en metros respecto al eje de los huesos."""

    def __init__(self, view: CharacterView, layout: CharacterLayout, front: np.ndarray) -> None:
        """`front` es la opacidad de la vista frontal, para igualar alturas y escala."""
        h, w = view.alpha.shape
        self._shape = (h, w)
        top, bottom = vertical_span(view.alpha)
        front_top, front_bottom = vertical_span(front)
        metres_per_v = layout.meter_per_norm_y * (front_bottom - front_top) / (bottom - top)
        self._metres_per_u = metres_per_v * w / h

        pose = view.pose_keypoints
        joints = [_midpoint(pose, pair) if pose is not None else None for pair in _AXIS]
        front_v = (
            0.5 * (layout.sh_l[1] + layout.sh_r[1]),
            layout.hip_y,
            0.5 * (layout.kn_l[1] + layout.kn_r[1]),
            0.5 * (layout.an_l[1] + layout.an_r[1]),
        )
        if not layout.is_full_body:
            joints[2:] = [None, None]
        seen = [(fv, *p) for fv, p in zip(front_v, joints) if p is not None and top < p[1] < bottom]
        # Alturas equivalentes en las dos imágenes, siempre crecientes.
        pairs = [(front_top, top), *((fv, v) for fv, _, v in seen), (front_bottom, bottom)]
        self._front_v, self._side_v = np.maximum.accumulate(np.array(pairs).T, axis=1)
        self._axis_v, self._axis_u = self._bone_axis(view.alpha, seen)

        self.arm = self._arm_mask(pose, (bottom - top) * h)
        self._solid = view.alpha >= _SOLID
        self._ahead, self._behind = self._measure((bottom - top) * h)

    def _bone_axis(self, alpha: np.ndarray, seen: list) -> tuple[np.ndarray, np.ndarray]:
        if seen:
            axis = np.array(sorted((v, u) for _, u, v in seen))
        else:
            _, cols = np.nonzero(alpha >= _SOLID)
            axis = np.array([[0.5, float(np.median(cols)) / alpha.shape[1]]])
        return axis[:, 0], axis[:, 1]

    def _arm_mask(self, pose: np.ndarray | None, height: float) -> np.ndarray:
        """Zona del brazo, que de perfil tapa el cuerpo y no cuenta como grosor."""
        h, w = self._shape
        mask = np.zeros((h, w), dtype=np.uint8)
        path = [_midpoint(pose, pair) if pose is not None else None for pair in _ARM]
        if any(p is None for p in path):
            return mask > 0
        path.append(path[2] + _HAND_REACH * (path[2] - path[1]))
        line = np.rint(np.array(path) * (w, h)).astype(np.int32)
        cv2.polylines(mask, [line], False, 1, max(1, int(round(2 * _ARM_RADIUS * height))))
        mask[: max(0, line[0, 1])] = 0  # Por encima del hombro solo hay cabeza y pelo
        return mask > 0

    def _measure(self, height: float) -> tuple[np.ndarray, np.ndarray]:
        """Grosor (delante, detrás) en metros por cada fila de la imagen."""
        h, w = self._shape
        rows = np.flatnonzero(self._solid.any(axis=1))
        last = w - 1 - self._solid[rows, ::-1].argmax(axis=1)
        first = self._solid[rows].argmax(axis=1)
        edges = []
        for edge, sign in ((last + 1, 1.0), (first, -1.0)):
            # Donde el borde es un brazo no se sabe el grosor: se interpola entre vecinos.
            known = ~self.arm[rows, np.clip(edge, 0, w - 1)]
            if not known.any():
                known[:] = True
            axis = np.interp((rows + 0.5) / h, self._axis_v, self._axis_u)
            depth = sign * (edge / w - axis) * self._metres_per_u
            line = np.interp(np.arange(h), rows[known], depth[known]).astype(np.float32)
            smooth = cv2.GaussianBlur(line[:, None], (0, 0), max(0.5, _SMOOTH * height))
            edges.append(np.maximum(_MIN_DEPTH_M, smooth.reshape(-1)))
        return edges[0], edges[1]

    def depth_at(self, front_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Grosor (delante, detrás) en metros para alturas de la vista frontal."""
        row = np.interp(front_v, self._front_v, self._side_v) * self._shape[0] - 0.5
        index = np.arange(self._shape[0])
        return np.interp(row, index, self._ahead), np.interp(row, index, self._behind)

    def locate(self, front_v: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posición (u, v) del perfil que corresponde a un punto de la superficie."""
        v = np.interp(front_v, self._front_v, self._side_v)
        u = np.interp(v, self._axis_v, self._axis_u) + z / self._metres_per_u
        return u, v

    def shows_body(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Si en ese punto del perfil se ve el cuerpo, y no el fondo ni un brazo delante."""
        h, w = self._shape
        col = np.clip((u * w).astype(int), 0, w - 1)
        row = np.clip((v * h).astype(int), 0, h - 1)
        return self._solid[row, col] & ~self.arm[row, col] & (u >= 0.0) & (u <= 1.0)


def refine_chin_from_profiles(
    layout: CharacterLayout,
    front_alpha: np.ndarray,
    side_views: tuple[CharacterView, ...],
) -> CharacterLayout:
    """Refina `chin_y` y `neck_y` buscando el escalón mentón->garganta en los perfiles."""
    if not side_views:
        return layout
    sh_y = 0.5 * (layout.sh_l[1] + layout.sh_r[1])
    nose_y = layout.nose_xy[1]
    span = sh_y - nose_y
    if span < 0.03:
        return layout

    vs = np.linspace(nose_y + 0.25 * span, sh_y, 48, dtype=np.float32)
    ahead = np.mean(
        [SideProfile(v, layout, front_alpha).depth_at(vs)[0] for v in side_views], axis=0
    )

    # La garganta es el mínimo de profundidad en la mitad inferior entre nariz y hombros.
    throat_start = len(vs) // 2
    min_i = throat_start + int(np.argmin(ahead[throat_start:]))
    if min_i < 3:
        return layout

    # Buscar el último pico de mentón justo encima de la garganta.
    above = ahead[:min_i]
    peak_i = int(np.argmax(above))
    # Preferir un pico local cercano a la garganta si sobresale al menos 1 cm sobre ella.
    for i in range(min_i - 2, 1, -1):
        if (
            ahead[i] >= ahead[i - 1]
            and ahead[i] >= ahead[i + 1]
            and ahead[i] - ahead[min_i] >= 0.010
        ):
            peak_i = i
            break
    if float(ahead[peak_i] - ahead[min_i]) < 0.010:
        return layout

    chin_y = float(np.clip(vs[peak_i], nose_y + 0.35 * span, sh_y - 0.008))
    throat_y = float(np.clip(vs[min_i], chin_y, sh_y))
    neck_y = float(np.clip(0.45 * chin_y + 0.55 * throat_y, chin_y, sh_y))
    return replace(layout, chin_y=chin_y, neck_y=neck_y, mouth_y=min(layout.mouth_y, chin_y))
