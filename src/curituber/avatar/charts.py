"""Despliega las láminas de la malla en plano para pintarlas sin estirar los costados."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

_MAX_STRETCH = 6.0  # Tramo más largo que ocupa una celda muy inclinada, en celdas
_PADDING = 2  # Píxeles entre piezas, para que el filtrado no las mezcle


@dataclass(frozen=True)
class Chart:
    """Lámina desplegada: qué celda de la rejilla corresponde a cada píxel, y al revés."""

    texel_xy: np.ndarray  # (v, 2) float32: píxel de cada vértice dentro de la pieza
    grid_col: np.ndarray  # (H, W) float32: columna de la rejilla de cada píxel
    grid_row: np.ndarray  # (H, W) float32: fila de la rejilla de cada píxel
    _nearest: tuple[np.ndarray, np.ndarray]

    def spread(self, field: np.ndarray) -> np.ndarray:
        """Lleva a los píxeles un valor conocido por celda, prolongándolo fuera de la lámina."""
        filled = field[self._nearest].astype(np.float32)
        return cv2.remap(
            filled, self.grid_col, self.grid_row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )


def unfold(mask: np.ndarray, z_cells: np.ndarray, density: float) -> Chart:
    """Despliega una lámina fila a fila: cada una ocupa su longitud real, no su proyección.

    `z_cells` es la altura en celdas y `density`, los píxeles por celda.
    """
    rows, cols = np.nonzero(mask)
    top, left, right = rows.min(), cols.min(), cols.max()
    inside = mask[top : rows.max() + 1, left : right + 1]
    z = np.where(inside, z_cells[top : rows.max() + 1, left : right + 1], 0.0)
    both = inside[:, 1:] & inside[:, :-1]
    step = np.where(both, np.minimum(np.hypot(1.0, np.diff(z, axis=1)), _MAX_STRETCH), 1.0)
    across = np.concatenate([np.zeros((len(step), 1)), np.cumsum(step, axis=1)], axis=1)
    # Cada fila se centra sobre la anterior, para que el dibujo no salga a escalones.
    for k in range(1, len(inside)):
        shared = inside[k] & inside[k - 1]
        if shared.any():
            across[k] -= np.median((across[k] - across[k - 1])[shared])
    across -= across[inside].min()

    height = int(np.ceil(len(inside) * density))
    width = int(np.ceil((across[inside].max() + 1.0) * density))
    local_rows = np.clip((np.arange(height) + 0.5) / density - 0.5, 0, len(inside) - 1)
    wanted = (np.arange(width) + 0.5) / density - 0.5
    columns = np.arange(inside.shape[1])
    grid_col = np.empty((height, width), dtype=np.float32)
    for k, row in enumerate(local_rows):
        a, b = int(row), min(int(row) + 1, len(inside) - 1)
        positions = across[a] + (row - a) * (across[b] - across[a])
        grid_col[k] = np.interp(wanted, positions, columns) + left

    texel = np.stack([across[inside], np.nonzero(inside)[0]], axis=1)
    nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return Chart(
        texel_xy=((texel + 0.5) * density).astype(np.float32),
        grid_col=grid_col,
        grid_row=np.repeat((local_rows + top)[:, None], width, axis=1).astype(np.float32),
        _nearest=(nearest[0], nearest[1]),
    )


class ChartAtlas:
    """Textura que va creciendo hacia abajo según se le añaden piezas."""

    def __init__(self, width: int = 1280) -> None:
        self.width = width
        self._pieces: list[tuple[int, int, np.ndarray]] = []
        self._x = self._y = self._shelf = 0

    @property
    def height(self) -> int:
        return max(1, self._y + self._shelf)

    def add(self, piece: np.ndarray) -> tuple[int, int]:
        """Coloca una pieza (h, w, 4) con 1 px replicado alrededor y devuelve su esquina interior."""
        pad = max(1, _PADDING // 2)
        padded = cv2.copyMakeBorder(piece, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape[:2]
        if self._x + pw > self.width and self._x:
            self._x, self._y, self._shelf = 0, self._y + self._shelf, 0
        slot = (self._x, self._y)
        self.width = max(self.width, pw)
        self._pieces.append((*slot, padded))
        self._x += pw
        self._shelf = max(self._shelf, ph)
        return slot[0] + pad, slot[1] + pad

    def image(self) -> np.ndarray:
        out = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        for x, y, piece in self._pieces:
            out[y : y + piece.shape[0], x : x + piece.shape[1]] = piece
        return out
