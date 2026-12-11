"""Rejilla sobre la que se construye la malla: silueta, partes y posición de cada celda."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.parts import BodyParts, segment_body
from curituber.avatar.surface import contour_offsets

_SOLID = 0.35


@dataclass(frozen=True)
class BodyGrid:
    """Silueta muestreada a la resolución de la malla y ya repartida en partes."""

    fg: np.ndarray  # (gh, gw) bool
    parts: BodyParts
    u: np.ndarray  # (gh, gw) float32: posición en la imagen [0..1], ceñida al contorno
    v: np.ndarray
    x: np.ndarray  # (gh, gw) float32: posición en metros, aún en la pose del dibujo
    y: np.ndarray
    cell_m: float  # Lado de una celda en metros


def sample_body(alpha: np.ndarray, layout: CharacterLayout, *, grid_height: int) -> BodyGrid:
    """Reduce la silueta a la rejilla de la malla y la reparte en partes del cuerpo."""
    gh = max(48, int(grid_height))
    gw = max(40, int(round(gh * layout.aspect_w_over_h)))
    coarse = cv2.resize(alpha.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    fg = coarse >= _SOLID
    if int(fg.sum()) < 12:
        raise ValueError("La silueta filtrada quedó demasiado pequeña para reconstruir malla 3D.")

    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    du, dv = contour_offsets(alpha, fg)
    u = np.clip(xx / max(1, gw - 1) + du, 0.0, 1.0)
    v = np.clip(yy / max(1, gh - 1) + dv, 0.0, 1.0)
    x, y = layout.to_world_xy(u, v)
    return BodyGrid(
        fg=fg,
        parts=segment_body(fg, layout),
        u=u,
        v=v,
        x=x,
        y=y,
        cell_m=layout.meter_per_norm_y / max(1, gh - 1),
    )
