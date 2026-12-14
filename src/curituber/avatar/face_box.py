"""Recuadro de un rasgo facial (ojo o boca) sobre el recorte frontal, en fracciones [0, 1]."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FacialFeatureBox:
    """Estado y geometría normalizada [0..1] de un rasgo facial en el recorte frontal.

    `radius_uv` es la mitad del ancho y del alto del recuadro; `center_uv`, su centro.
    """

    present: bool
    center_uv: tuple[float, float]
    radius_uv: tuple[float, float]
    confidence: float
    source: str  # "manual" | "mediapipe" | "visual" | "absent"

    def to_dict(self) -> dict[str, object]:
        return {
            "present": bool(self.present),
            "center": [round(float(self.center_uv[0]), 5), round(float(self.center_uv[1]), 5)],
            "radius": [round(float(self.radius_uv[0]), 5), round(float(self.radius_uv[1]), 5)],
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
        }


def patch_bounds(
    center_uv: tuple[float, float], radius_uv: tuple[float, float], h: int, w: int
) -> tuple[int, int, int, int]:
    """Píxeles `(x0, y0, x1, y1)` del recuadro en una imagen `h × w`, con al menos 3 de lado."""
    cx, cy = center_uv[0] * w, center_uv[1] * h
    rx, ry = max(3.0, radius_uv[0] * w), max(3.0, radius_uv[1] * h)
    x0 = max(0, round(cx - rx))
    x1 = min(w, max(x0 + 3, round(cx + rx)))
    y0 = max(0, round(cy - ry))
    y1 = min(h, max(y0 + 3, round(cy + ry)))
    return x0, y0, x1, y1
