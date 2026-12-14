"""Dibujo de los recuadros de ojos y boca del editor: borde, asas y retícula del centro."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from curituber.app.points_face import HANDLES, handle_name
from curituber.app.points_model import PointsModel
from curituber.avatar.pose_points import FACE_EDITABLE_POINTS

_COLORS = {
    "ojo izq": (70, 215, 255),
    "ojo der": (70, 215, 255),
    "boca": (235, 85, 195),
}
_HANDLE_PX = 3  # Medio lado del asa, en píxeles de pantalla
_HOVER_COLOR = (255, 240, 90)
_GRAB_COLOR = (80, 255, 255)
_MIN_DRAWN_PX = 6  # Un recuadro más pequeño que esto en pantalla se dibuja solo con su centro

Pixel = Callable[[tuple[float, float]], tuple[int, int]]


def draw_face_boxes(
    canvas: np.ndarray, model: PointsModel, to_px: Pixel, hover_name: str | None
) -> None:
    """Recuadro translúcido de cada rasgo presente, con sus 8 asas; las ausentes no se dibujan."""
    for box in FACE_EDITABLE_POINTS:
        if box in model.hidden:
            continue
        cx, cy = model.position[box]
        rx, ry = model.size[box]
        x0, y0 = to_px((cx - rx, cy - ry))
        x1, y1 = to_px((cx + rx, cy + ry))
        color = _COLORS[box]
        if x1 - x0 >= _MIN_DRAWN_PX and y1 - y0 >= _MIN_DRAWN_PX:
            _fill_box(canvas, (x0, y0, x1, y1), color)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 0, 0), 3, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        active = model.grabbed or hover_name
        for h in HANDLES:
            name = handle_name(box, h)
            hot = name == active
            px, py = to_px(model.locate(name))
            side = _HANDLE_PX + (2 if hot else 0)
            edge = (
                _GRAB_COLOR if name == model.grabbed else _HOVER_COLOR if hot else (255, 255, 255)
            )
            cv2.rectangle(canvas, (px - side, py - side), (px + side, py + side), (0, 0, 0), 2)
            cv2.rectangle(canvas, (px - side, py - side), (px + side, py + side), edge, -1)


def _fill_box(
    canvas: np.ndarray, rect: tuple[int, int, int, int], color: tuple[int, int, int]
) -> None:
    """Relleno del 14 % del color del rasgo, solo dentro del lienzo."""
    h, w = canvas.shape[:2]
    x0, y0, x1, y1 = max(0, rect[0]), max(0, rect[1]), min(w, rect[2]), min(h, rect[3])
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    tint = np.array(color, dtype=np.float32)
    roi[:] = (roi.astype(np.float32) * 0.86 + tint * 0.14).astype(np.uint8)
