"""Recuadros de ojos y boca del editor: tamaño por defecto y asas para cambiarlo.

Cada rasgo es un recuadro centrado en su punto de referencia. El tamaño `(rx, ry)` es la mitad
del ancho y del alto, en fracciones de la imagen. Las asas son 8 puntos sobre el borde (esquinas
y mitades de los lados) que se nombran `"<rasgo>:<asa>"`, p. ej. `"boca:ne"`; arrastrar una
mueve ese borde y el recuadro crece o se encoge simétrico alrededor de su centro. Todo son
funciones puras: no dibujan ni abren ventanas.
"""

from __future__ import annotations

from curituber.avatar.pose_points import FACE_EDITABLE_POINTS

Point = tuple[float, float]
Size = tuple[float, float]

# Asas por su punto cardinal en la imagen (n = arriba): (lado en x, lado en y), -1/0/+1.
HANDLES: dict[str, tuple[int, int]] = {
    "nw": (-1, -1),
    "n": (0, -1),
    "ne": (1, -1),
    "e": (1, 0),
    "se": (1, 1),
    "s": (0, 1),
    "sw": (-1, 1),
    "w": (-1, 0),
}
MIN_HALF, MAX_HALF = 0.002, 0.2  # Medio tamaño mínimo y máximo (fracción de la imagen)


def handle_name(box: str, handle: str) -> str:
    return f"{box}:{handle}"


def split_handle(name: str) -> tuple[str, str] | None:
    """`"boca:ne"` -> `("boca", "ne")`; None si `name` es un punto y no un asa."""
    box, sep, handle = name.partition(":")
    return (box, handle) if sep and box in FACE_EDITABLE_POINTS and handle in HANDLES else None


def handle_point(center: Point, size: Size, handle: str) -> Point:
    """Dónde está el asa `handle` de un recuadro."""
    sx, sy = HANDLES[handle]
    return center[0] + sx * size[0], center[1] + sy * size[1]


def resize_to(center: Point, size: Size, handle: str, x: float, y: float) -> Size:
    """Tamaño que tiene el recuadro si el asa `handle` se arrastra hasta `(x, y)`."""
    sx, sy = HANDLES[handle]
    rx = min(MAX_HALF, max(MIN_HALF, abs(x - center[0]))) if sx else size[0]
    ry = min(MAX_HALF, max(MIN_HALF, abs(y - center[1]))) if sy else size[1]
    return rx, ry


def guess_boxes(nose: Point, chin: Point, image_aspect: float) -> dict[str, tuple[Point, Size]]:
    """Recuadros de ojos y boca de un rostro de proporciones normales, de la nariz y el mentón.

    `image_aspect` es ancho/alto de la imagen: una distancia medida en alto se pasa a fracción de
    ancho dividiéndola entre él. Los ojos quedan sobre la nariz a ~60 % del tramo nariz-mentón.
    """
    face_h = max(0.025, chin[1] - nose[1])
    wide = 1.0 / max(0.2, image_aspect)  # Fracción de ancho de un tramo medido en alto
    eye_y, eye_dx = nose[1] - 0.60 * face_h, 0.44 * face_h * wide
    eye_size = (0.21 * face_h * wide, 0.11 * face_h)
    return {
        "ojo izq": ((nose[0] + eye_dx, eye_y), eye_size),
        "ojo der": ((nose[0] - eye_dx, eye_y), eye_size),
        "boca": ((nose[0], nose[1] + 0.44 * face_h), (0.34 * face_h * wide, 0.10 * face_h)),
    }
