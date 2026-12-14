"""Forma y pintura de cada lámina de la malla.

Separa *qué volumen y qué color* tiene el personaje (depende de las imágenes que haya) de
*cómo se monta y se mueve* (`mesh_builder`, igual para todos).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from curituber.avatar.body_grid import BodyGrid
from curituber.avatar.parts import ARMS, HEAD, L_ARM, L_LEG, R_ARM, R_LEG, TORSO
from curituber.avatar.surface import inflate

if TYPE_CHECKING:
    from curituber.avatar.finger_capsules import HandFingerMesh

_THICKNESS_M = {HEAD: 0.105, TORSO: 0.110, L_ARM: 0.046, R_ARM: 0.046, L_LEG: 0.062, R_LEG: 0.062}


@dataclass(frozen=True)
class Sheet:
    """Cara delantera o trasera de una parte del cuerpo."""

    part: int
    mask: np.ndarray  # (gh, gw) bool: celdas que ocupa
    z: np.ndarray  # (gh, gw) float32: altura en metros de cada celda
    normals: np.ndarray  # (v, 3) float32: una por celda de `mask`
    is_back: bool = False
    is_covered: bool = False  # Torso que un brazo tapaba en la imagen
    rim: np.ndarray | None = None  # (v,) bool: celdas del canto, donde se junta con la otra cara


class Shaper(Protocol):
    def heights(
        self, part: int, mask: np.ndarray, context: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Alturas (frente, espalda) de una parte; `context` es la silueta que la rodea."""
        ...


class Painter(Protocol):
    def paint(self, sheet: Sheet) -> np.ndarray:
        """Posición (v, 2) en la textura de cada vértice, en las unidades de `size`."""
        ...

    def paint_fingers(self, part: int, fingers: HandFingerMesh) -> np.ndarray:
        """Posición (v, 2) en la textura de las cápsulas 3D de dedos, en unidades de `size`."""
        ...

    @property
    def size(self) -> tuple[float, float]:
        """Ancho y alto por los que dividir lo que devuelve `paint`."""
        ...

    @property
    def atlas(self) -> np.ndarray:
        """Textura (H, W, 4) uint8 ya terminada."""
        ...


class TypicalShaper:
    """Grosor típico de cada parte: con una sola imagen no se ve cuánto abulta."""

    def __init__(self, body: BodyGrid, depth: np.ndarray) -> None:
        gh, gw = body.fg.shape
        self._depth = cv2.resize(depth.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)

    def heights(
        self, part: int, mask: np.ndarray, context: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return inflate(
            mask,
            context,
            self._depth,
            thickness=_THICKNESS_M[part],
            relief=0.045 if part in (HEAD, TORSO) else 0.025,
        )


class DualPainter:
    """Atlas doble: el frente a la izquierda y la espalda, inventada, a la derecha."""

    size = (1.0, 1.0)

    def __init__(self, body: BodyGrid, atlas: np.ndarray) -> None:
        self._body = body
        self.atlas = atlas

    def paint(self, sheet: Sheet) -> np.ndarray:
        # Lo que tapa un brazo se pinta con la espalda, donde ese brazo ya está borrado.
        from_back = sheet.is_covered or (sheet.is_back and sheet.part not in ARMS)
        u, v = self._body.u[sheet.mask], self._body.v[sheet.mask]
        return np.stack([0.5 * u + 0.5 * from_back, v], axis=1)

    def paint_fingers(self, part: int, fingers: HandFingerMesh) -> np.ndarray:
        del part
        u = 0.5 * fingers.front_uv[:, 0] + 0.5 * (fingers.dorsal >= 0.5).astype(np.float32)
        return np.stack([u, fingers.front_uv[:, 1]], axis=1)
