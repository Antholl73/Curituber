"""Hojas de personaje: localiza las figuras dibujadas en una misma imagen."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from curituber.avatar.matting import flat_background_color, has_usable_alpha

_MIN_FIGURES, _MAX_FIGURES = 2, 6
_SAME_HEIGHT = 0.85  # Altura mínima de cada figura respecto a la más alta
_MIN_AREA = 0.10  # Área mínima de cada figura respecto a la mayor
_TOLERANCE = 14  # Diferencia con el fondo (0..255) para contar como dibujo
_WORK_DIM = 900  # Basta una copia pequeña para encontrar las figuras
_MARGIN = 0.03  # Aire alrededor de cada figura, en fracción de su altura

Crop = tuple[slice, slice]  # (filas, columnas)


def _drawn_pixels(rgba: np.ndarray) -> np.ndarray | None:
    if has_usable_alpha(rgba):
        return rgba[:, :, 3] > 60
    background = flat_background_color(rgba[:, :, :3])
    if background is None:
        return None
    return np.abs(rgba[:, :, :3].astype(np.int16) - background).max(axis=2) > _TOLERANCE


def find_figures(rgba: np.ndarray) -> list[Crop]:
    """Recortes de cada figura de izquierda a derecha; vacío si no es una hoja de vistas."""
    h, w = rgba.shape[:2]
    scale = min(1.0, _WORK_DIM / max(h, w))
    small = cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    drawn = _drawn_pixels(small)
    if drawn is None:
        return []

    joined = cv2.morphologyEx(drawn.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    solid = ndimage.binary_fill_holes(joined)
    regions, count = ndimage.label(solid)
    boxes = ndimage.find_objects(regions)
    areas = ndimage.sum_labels(solid, regions, np.arange(1, count + 1))
    heights = np.array([rows.stop - rows.start for rows, _ in boxes])
    if not count:
        return []
    keep = (heights >= _SAME_HEIGHT * heights.max()) & (areas >= _MIN_AREA * areas.max())
    figures = sorted((boxes[i] for i in np.flatnonzero(keep)), key=lambda box: box[1].start)
    if not _MIN_FIGURES <= len(figures) <= _MAX_FIGURES:
        return []

    crops: list[Crop] = []
    for k, (rows, cols) in enumerate(figures):
        margin = _MARGIN * (rows.stop - rows.start)
        # El margen lateral nunca invade a la figura vecina.
        left = 0.5 * (figures[k - 1][1].stop + cols.start) if k else 0.0
        right = 0.5 * (cols.stop + figures[k + 1][1].start) if k + 1 < len(figures) else w * scale
        top, bottom = rows.start - margin, rows.stop + margin
        start, stop = max(left, cols.start - margin), min(right, cols.stop + margin)
        crops.append(
            (
                slice(max(0, int(top / scale)), min(h, int(np.ceil(bottom / scale)))),
                slice(max(0, int(start / scale)), min(w, int(np.ceil(stop / scale)))),
            )
        )
    return crops
