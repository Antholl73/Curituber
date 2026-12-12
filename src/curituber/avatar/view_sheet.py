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


def _strip_guide_lines(drawn: np.ndarray) -> np.ndarray:
    """Quita líneas finas horizontales (suelo, marco o guías) que unen figuras vecinas."""
    sh, sw = drawn.shape
    u8 = drawn.astype(np.uint8)
    # Lo que tiene grosor vertical suficiente pertenece al cuerpo; solo inspeccionamos trazos finos.
    k_v = max(7, int(0.025 * sh))
    thick = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((k_v, 1), dtype=np.uint8))
    thin = cv2.subtract(u8, thick)
    # Cerrar micro-cortes JPEG y detectar líneas horizontales continuas largas (>= 10% del ancho).
    thin_h = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, np.ones((1, 5), dtype=np.uint8))
    k_h = max(32, sw // 10)
    h_lines = cv2.morphologyEx(thin_h, cv2.MORPH_OPEN, np.ones((1, k_h), dtype=np.uint8))
    if not h_lines.any():
        return drawn
    kill = cv2.dilate(h_lines, np.ones((3, 1), dtype=np.uint8)) > 0
    return drawn & ~(kill & (thick == 0))


def find_figures(rgba: np.ndarray) -> list[Crop]:
    """Recortes de cada figura de izquierda a derecha; vacío si no es una hoja de vistas."""
    h, w = rgba.shape[:2]
    scale = min(1.0, _WORK_DIM / max(h, w))
    small = cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    drawn = _drawn_pixels(small)
    if drawn is None:
        return []
    drawn = _strip_guide_lines(drawn)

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
