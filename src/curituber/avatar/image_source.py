"""Lectura de la imagen de referencia."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_SOURCE_DIM = 1536  # Más resolución no mejora el avatar y sí dispara RAM y tiempo
MAX_SHEET_DIM = 4096  # Una hoja reparte sus píxeles entre varias figuras


def load_reference_rgba(image_path: Path, *, max_dim: int = MAX_SOURCE_DIM) -> np.ndarray:
    """Abre la imagen respetando su orientación EXIF y limitando su tamaño."""
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGBA")
    image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)
