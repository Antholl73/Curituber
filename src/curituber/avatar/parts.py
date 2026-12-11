"""Reparto del personaje en cabeza, torso, brazos y piernas según el hueso más cercano.

La cercanía se mide *caminando por dentro de la silueta*, no en línea recta: una espada o
un ala pertenecen a la extremidad que las sujeta aunque pasen por encima de la cabeza.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from curituber.avatar.landmarks import (
    LEFT_ARM_LIMB,
    LEFT_LEG_LIMB,
    RIGHT_ARM_LIMB,
    RIGHT_LEG_LIMB,
    CharacterLayout,
)
from curituber.avatar.silhouette import Point

HEAD, TORSO, L_ARM, R_ARM, L_LEG, R_LEG = range(6)
ARMS = (L_ARM, R_ARM)
LEGS = (L_LEG, R_LEG)
BACKGROUND = -1

_OUTSIDE_COST = 8.0  # Salirse de la silueta cuesta: solo se cruza para piezas sueltas
_ARM_CLEARANCE = 0.30  # Margen de un brazo delante del torso, en anchos de hombros
_HAND_REACH = 0.50  # Prolongación de la mano tras la muñeca, en antebrazos


@dataclass(frozen=True)
class BodyParts:
    """Etiqueta por celda y avance a lo largo de cada extremidad."""

    labels: np.ndarray  # (gh, gw) int8: HEAD..R_LEG o BACKGROUND
    progress: np.ndarray  # (gh, gw) float32: 0..1 hueso superior, 1..2 inferior, 2..3 mano/pie
    reach: np.ndarray  # (gh, gw) float32: celdas hasta el hueso, por dentro de la silueta
    behind_arms: np.ndarray  # (gh, gw) bool: torso tapado por un brazo en la imagen


class _Seeds:
    """Celdas de partida (huesos) con su etiqueta y su avance; la primera en llegar manda."""

    def __init__(self, fg: np.ndarray) -> None:
        self._fg = fg
        self.label = np.full(fg.size, BACKGROUND, dtype=np.int8)
        self.progress = np.zeros(fg.size, dtype=np.float32)

    def add_bone(self, part: int, a: np.ndarray, b: np.ndarray, p0: float, p1: float) -> None:
        steps = max(2, int(2.0 * float(np.hypot(*(b - a)))) + 1)
        t = np.linspace(0.0, 1.0, steps)
        cells = np.rint(a[None] + t[:, None] * (b - a)[None]).astype(int)
        h, w = self._fg.shape
        ok = (cells[:, 0] >= 0) & (cells[:, 0] < w) & (cells[:, 1] >= 0) & (cells[:, 1] < h)
        cells, t = cells[ok], t[ok]
        self._claim(part, cells[:, 1] * w + cells[:, 0], p0 + t * (p1 - p0))

    def add_area(self, part: int, mask: np.ndarray) -> None:
        self._claim(part, np.flatnonzero(mask), 0.0)

    def _claim(self, part: int, cells: np.ndarray, progress: np.ndarray | float) -> None:
        values = np.broadcast_to(np.asarray(progress, dtype=np.float32), cells.shape)
        free = self._fg.ravel()[cells] & (self.label[cells] == BACKGROUND)
        self.label[cells[free]] = part
        self.progress[cells[free]] = values[free]


def _neighbour_graph(fg: np.ndarray) -> coo_matrix:
    """Grafo de celdas vecinas cuyo coste es la distancia, penalizada fuera de la silueta."""
    h, w = fg.shape
    ids = np.arange(h * w).reshape(h, w)
    starts, ends, costs = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        rows, next_rows = slice(0, h - dy), slice(dy, h)
        cols = slice(max(0, -dx), w - max(0, dx))
        next_cols = slice(max(0, dx), w - max(0, -dx))
        inside = fg[rows, cols] & fg[next_rows, next_cols]
        starts.append(ids[rows, cols].ravel())
        ends.append(ids[next_rows, next_cols].ravel())
        costs.append(np.hypot(dy, dx) * np.where(inside, 1.0, _OUTSIDE_COST).ravel())
    return coo_matrix(
        (np.concatenate(costs), (np.concatenate(starts), np.concatenate(ends))),
        shape=(h * w, h * w),
    )


def _polygon(shape: tuple[int, int], corners: list[np.ndarray]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(np.array(corners)).astype(np.int32), 1)
    return mask > 0


def segment_body(fg: np.ndarray, layout: CharacterLayout) -> BodyParts:
    """Etiqueta cada celda activa con la parte del cuerpo a la que pertenece."""
    gh, gw = fg.shape

    def cell(point: Point) -> np.ndarray:
        return np.array([point[0] * (gw - 1), point[1] * (gh - 1)], dtype=np.float64)

    sh_l, sh_r = cell(layout.sh_l), cell(layout.sh_r)
    hip_l, hip_r = cell(layout.hip_l), cell(layout.hip_r)
    sh_mid, hip_mid = 0.5 * (sh_l + sh_r), 0.5 * (hip_l + hip_r)
    shoulder_span = max(2.0, float(np.hypot(*(sh_l - sh_r))))
    arms, legs = {}, {}
    if LEFT_ARM_LIMB in layout.limbs:
        arms[L_ARM] = (sh_l, cell(layout.el_l), cell(layout.wr_l))
    if RIGHT_ARM_LIMB in layout.limbs:
        arms[R_ARM] = (sh_r, cell(layout.el_r), cell(layout.wr_r))
    if LEFT_LEG_LIMB in layout.limbs:
        legs[L_LEG] = (hip_l, cell(layout.kn_l), cell(layout.an_l))
    if RIGHT_LEG_LIMB in layout.limbs:
        legs[R_LEG] = (hip_r, cell(layout.kn_r), cell(layout.an_r))

    trunk = fg & _polygon(
        fg.shape,
        [sh_r + 0.15 * (sh_mid - sh_r), sh_l + 0.15 * (sh_mid - sh_l), hip_l, hip_r],
    )
    if not legs:
        # Piernas sin localizar: su ropa es del torso, no de la mano que cuelga al lado.
        down = np.array([0.0, float(gh)])
        trunk |= fg & _polygon(fg.shape, [hip_r, hip_l, hip_l + down, hip_r + down])
    near_arm = np.zeros(fg.shape, dtype=np.uint8)
    thickness = max(1, int(round(2.0 * _ARM_CLEARANCE * shoulder_span)))
    for shoulder, elbow, wrist in arms.values():
        path = np.array([shoulder + 0.6 * (elbow - shoulder), elbow, wrist])
        cv2.polylines(near_arm, [np.rint(path).astype(np.int32)], False, 1, thickness)

    seeds = _Seeds(fg)
    for part, (shoulder, elbow, wrist) in arms.items():
        seeds.add_bone(part, shoulder + 0.2 * (elbow - shoulder), elbow, 0.2, 1.0)
        seeds.add_bone(part, elbow, wrist, 1.0, 2.0)
        seeds.add_bone(part, wrist, wrist + _HAND_REACH * (wrist - elbow), 2.0, 3.0)
    nose = cell(layout.nose_xy)
    chin = cell((layout.nose_xy[0], layout.chin_y))
    seeds.add_bone(HEAD, chin, nose, 0.0, 0.0)
    seeds.add_bone(HEAD, nose, cell((layout.nose_xy[0], layout.head_top_y)), 0.0, 0.0)
    for part, (hip, knee, ankle) in legs.items():
        seeds.add_bone(part, hip + 0.12 * (knee - hip), knee, 0.12, 1.0)
        seeds.add_bone(part, knee, ankle, 1.0, 2.0)
        seeds.add_bone(part, ankle, ankle + 0.2 * (ankle - knee), 2.0, 3.0)
    seeds.add_area(TORSO, trunk & (near_arm == 0))
    seeds.add_bone(TORSO, sh_mid, hip_mid, 0.0, 0.0)

    origin = np.flatnonzero(seeds.label != BACKGROUND)
    reach, _, nearest = dijkstra(
        _neighbour_graph(fg).tocsr(),
        directed=False,
        indices=origin,
        return_predecessors=True,
        min_only=True,
    )
    labels = np.where(fg.ravel(), seeds.label[nearest], BACKGROUND).reshape(gh, gw)
    return BodyParts(
        labels=labels.astype(np.int8),
        progress=seeds.progress[nearest].reshape(gh, gw),
        reach=reach.reshape(gh, gw).astype(np.float32),
        behind_arms=trunk & np.isin(labels, ARMS),
    )
