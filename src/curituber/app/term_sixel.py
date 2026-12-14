"""Codificador sixel mínimo (paleta de hasta 255 colores, transparencia y compresión RLE)."""

from __future__ import annotations

import numpy as np


def _rle(codes: np.ndarray) -> str:
    """Comprime repeticiones de un mismo carácter sixel con `!n`."""
    if codes.size == 0:
        return ""
    cuts = np.flatnonzero(np.diff(codes)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [codes.size]))
    parts: list[str] = []
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        ch = chr(int(codes[start]))
        n = end - start
        parts.append(f"!{n}{ch}" if n > 3 else ch * n)
    return "".join(parts)


def encode_sixel(rgba: np.ndarray, *, colors: int = 128, erase: bool = False) -> str:
    """Imagen RGBA → secuencia sixel; lo transparente no se pinta (se ve lo que hubiera).

    Con `erase`, lo transparente se pinta del color de fondo de la terminal: así un fotograma
    tapa del todo al anterior al animar.
    """
    from PIL import Image

    h, w = rgba.shape[:2]
    solid = rgba[..., 3] >= 128
    quant = Image.fromarray(np.ascontiguousarray(rgba[..., :3])).quantize(
        colors=max(2, min(255, colors)), method=Image.Quantize.MEDIANCUT
    )
    index = np.asarray(quant, dtype=np.int32).copy()
    index[~solid] = -1
    palette = np.asarray(quant.getpalette() or [], dtype=np.int32).reshape(-1, 3)

    out = [f'\x1bP0;{0 if erase else 1};0q"1;1;{w};{h}']
    used = np.unique(index[index >= 0])
    for c in used.tolist():
        r, g, b = (palette[c] * 100 + 127) // 255
        out.append(f"#{c};2;{r};{g};{b}")
    weights = (1 << np.arange(6, dtype=np.int32))[:, None]
    for top in range(0, h, 6):
        band = index[top : top + 6]
        if band.shape[0] < 6:
            pad = np.full((6 - band.shape[0], w), -1, dtype=np.int32)
            band = np.concatenate([band, pad], axis=0)
        rows: list[str] = []
        for c in np.unique(band[band >= 0]).tolist():
            bits = ((band == c) * weights).sum(axis=0)
            last = int(np.flatnonzero(bits).max()) + 1
            rows.append(f"#{c}{_rle(bits[:last] + 63)}")
        out.append("$".join(rows) + "-")
    out.append("\x1b\\")
    return "".join(out)
