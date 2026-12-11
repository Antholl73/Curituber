"""Volumen a partir de los perfiles reales del personaje."""

from __future__ import annotations

import cv2
import numpy as np

from curituber.avatar.body_grid import BodyGrid
from curituber.avatar.parts import ARMS, LEGS
from curituber.avatar.side_profile import SideProfile
from curituber.avatar.surface import local_radius

_FLATTEST = 1.7  # Grosor máximo de una pieza respecto a su ancho: cuernos, mechones, orejas
_HAND_RATIO = 0.7  # Las manos son más planas que el brazo
_FOOT_START = 1.85  # Avance de la pierna a partir del cual es pie, que sí es más largo que ancho
_SOLE_ROWS = 0.06  # Parte baja de la silueta que apoya en el suelo
_RELIEF_M = 0.02  # Detalle de la cara delantera según la profundidad estimada


class ViewsShaper:
    """Da a cada parte el grosor que se ve de perfil y la redondea hacia los bordes."""

    def __init__(
        self, body: BodyGrid, profiles: list[SideProfile], depth: np.ndarray
    ) -> None:
        gh, gw = body.fg.shape
        self._body = body
        self._depth = cv2.resize(depth.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        measured = [profile.depth_at(body.v) for profile in profiles]
        self._ahead, self._behind = (
            (np.mean(side, axis=0) for side in zip(*measured)) if measured else (None, None)
        )

    def heights(
        self, part: int, mask: np.ndarray, context: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        edt = self._edge_distance(context, standing=part in LEGS)
        radius = np.maximum(1.0, local_radius(edt))
        dome = np.sqrt(np.maximum(0.0, 1.0 - (1.0 - np.clip(edt / radius, 0.0, 1.0)) ** 2))
        ahead, behind = self._thickness(part, radius * self._body.cell_m)

        bump = (self._depth - float(np.median(self._depth[mask]))) * _RELIEF_M
        front = np.maximum(0.0, ahead * dome + bump * np.clip(edt / 4.0, 0.0, 1.0))
        back = -behind * dome
        rim = cv2.erode(context.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
        front[rim] = back[rim] = 0.0
        return front.astype(np.float32), back.astype(np.float32)

    def _thickness(self, part: int, width_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        progress = self._body.parts.progress
        if part in ARMS or self._ahead is None:
            # De perfil un brazo separado del cuerpo se confunde con él: se supone redondo.
            is_hand = (part in ARMS) & (progress > 2.0)
            thick = np.where(is_hand, _HAND_RATIO, 1.0) * width_m
            return thick, thick
        limit = _FLATTEST * width_m
        if part in LEGS:
            limit = np.where(progress > _FOOT_START, np.inf, limit)
        return np.minimum(self._ahead, limit), np.minimum(self._behind, limit)

    @staticmethod
    def _edge_distance(context: np.ndarray, *, standing: bool) -> np.ndarray:
        """Celdas hasta el borde; la suela no cuenta, o los pies serían globos."""
        gh, gw = context.shape
        pad = max(2, gh // 8)
        tall = np.vstack([context, np.zeros((pad, gw), dtype=bool)]).astype(np.uint8)
        if standing and context.any():
            lowest = gh - 1 - context[::-1].argmax(axis=0)
            ground = np.flatnonzero(context.any(axis=1))[-1]
            for col in np.flatnonzero(context.any(axis=0) & (lowest > ground - _SOLE_ROWS * gh)):
                tall[lowest[col] :, col] = 1
        edt = cv2.distanceTransform(tall, cv2.DIST_L2, 5)[:gh]
        return np.maximum(0.0, edt - 1.0)
