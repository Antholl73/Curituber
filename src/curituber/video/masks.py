"""Secuencias de máscaras binarias empaquetadas a 1 bit por píxel (8× menos RAM, sin pérdidas).

Las máscaras de SAM 2.1, del borrado y del flujo óptico solo valen `0` o `255`, así que guardarlas
con `np.packbits` es exacto: al desempaquetar se recupera el mismo `uint8` byte a byte. Así un plano
de 1 minuto a 1080p ocupa ~470 MB en vez de ~3.7 GB, y cada fase desempaqueta solo el frame que usa.

Solo depende de NumPy (se puede importar desde el menú sin cargar ONNX ni OpenCV).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class PackedMaskSequence:
    """Secuencia `(N, H, W)` de máscaras `0/255` guardada como bits `(N, H, ceil(W/8))`.

    - `seq[i]` devuelve el frame `i` desempaquetado como `uint8` `0/255` (una copia nueva).
    - `seq[i] = mascara` lo empaqueta (cualquier valor `> 0` cuenta como `255`).
    """

    def __init__(self, n: int, height: int, width: int, packed: np.ndarray | None = None) -> None:
        self.shape: tuple[int, int, int] = (int(n), int(height), int(width))
        row_bytes = (int(width) + 7) // 8
        if packed is None:
            packed = np.zeros((int(n), int(height), row_bytes), dtype=np.uint8)
        elif packed.shape != (int(n), int(height), row_bytes) or packed.dtype != np.uint8:
            raise ValueError(f"Bits empaquetados con forma inválida {packed.shape} para {self.shape}.")
        self.packed = packed

    @classmethod
    def from_array(cls, masks: np.ndarray) -> PackedMaskSequence:
        """Empaqueta un array `(N, H, W)` completo (p. ej. un caché antiguo sin empaquetar)."""
        arr = np.asarray(masks)
        if arr.ndim != 3:
            raise ValueError(f"Se esperaba un array (N, H, W) y llegó {arr.shape}.")
        n, h, w = arr.shape
        seq = cls(n, h, w)
        for i in range(n):
            seq.packed[i] = np.packbits(arr[i] > 0, axis=-1)
        return seq

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def height(self) -> int:
        return self.shape[1]

    @property
    def width(self) -> int:
        return self.shape[2]

    @property
    def nbytes(self) -> int:
        return int(self.packed.nbytes)

    def __getitem__(self, idx: int) -> np.ndarray:
        bits = np.unpackbits(self.packed[int(idx)], axis=-1, count=self.shape[2])
        bits *= 255  # 0/1 -> 0/255 in-place (unpackbits ya devuelve un array nuevo)
        return bits

    def __setitem__(self, idx: int, mask: np.ndarray) -> None:
        self.packed[int(idx)] = np.packbits(np.asarray(mask) > 0, axis=-1)

    def frame_any(self, idx: int) -> bool:
        """True si el frame `idx` tiene algún píxel activo (sin desempaquetar)."""
        return bool(self.packed[int(idx)].any())

    def any(self) -> bool:
        """True si algún frame de la secuencia tiene píxeles activos."""
        return bool(self.packed.any())

    def to_array(self) -> np.ndarray:
        """Desempaqueta toda la secuencia `(N, H, W)` (solo para pruebas o clips cortos)."""
        out = np.unpackbits(self.packed, axis=-1, count=self.shape[2])
        out *= 255
        return out


def save_mask_npz(dst: Path, masks: PackedMaskSequence, **extra: np.ndarray) -> None:
    """Guarda la secuencia empaquetada junto con metadatos (`scores`, firmas, etc.)."""
    np.savez_compressed(
        dst,
        masks_packed=masks.packed,
        mask_shape=np.asarray(masks.shape, dtype=np.int64),
        **extra,  # type: ignore[arg-type]
    )


def load_mask_sequence(path: Path) -> PackedMaskSequence | None:
    """Carga máscaras de un `.npz` (formato empaquetado nuevo o `masks` sin empaquetar antiguo)."""
    src = Path(path)
    if not src.is_file():
        return None
    with np.load(src) as data:
        if "masks_packed" in data and "mask_shape" in data:
            n, h, w = (int(v) for v in np.asarray(data["mask_shape"]).reshape(-1)[:3])
            return PackedMaskSequence(n, h, w, np.asarray(data["masks_packed"], dtype=np.uint8))
        if "masks" in data:
            arr = np.asarray(data["masks"])
            if arr.ndim != 3:
                return None
            return PackedMaskSequence.from_array(arr)
    return None
