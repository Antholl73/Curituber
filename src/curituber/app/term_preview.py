"""Vista previa pequeña de una imagen a la derecha del texto, dentro de la terminal.

`preview_frame` reparte el ancho: el texto de la izquierda nunca baja de `LEFT_MIN` columnas y la
imagen no pasa de `PREVIEW_MAX_COLS × PREVIEW_MAX_ROWS` celdas; si no cabe una vista previa útil,
no se dibuja. La imagen va con el protocolo de kitty o sixel si la terminal lo admite; si no, con
cuadrantes (`▘▝▖▗▚▞▀▄▌▐…`, 2×2 píxeles por celda) en color verdadero o 256 colores, o, sin color,
con caracteres ASCII según el brillo.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

LEFT_MIN = 40  # El recuadro de la izquierda no se estrecha más que esto
LEFT_MAX = 60
GAP = 2  # Columnas vacías entre el texto y la imagen
PREVIEW_MIN_COLS = 12
PREVIEW_MIN_ROWS = 5
PREVIEW_MAX_COLS = 30  # Vista previa pequeña: no compite con el texto
PREVIEW_MAX_ROWS = 12
RESERVED_ROWS = 6  # Filas libres debajo para la ruta y las preguntas que siguen
_ASCII_RAMP = " .:-=+*#%@"
# Cuadrante por máscara: bit 1 = arriba izq., 2 = arriba der., 4 = abajo izq., 8 = abajo der.
QUADRANTS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"
_RST = "\x1b[0m"


@dataclass(frozen=True)
class PreviewLayout:
    """Dónde va cada cosa: ancho del texto, columna de la imagen y su tamaño en celdas."""

    left_width: int
    col: int  # Primera columna de la imagen (empieza en 0)
    cols: int
    rows: int


def preview_frame(
    term_cols: int,
    term_rows: int,
    *,
    max_cols: int = PREVIEW_MAX_COLS,
    max_rows: int = PREVIEW_MAX_ROWS,
) -> PreviewLayout | None:
    """Hueco máximo para la vista previa a la derecha (`None` si la terminal no da para ello)."""
    left = min(LEFT_MAX, term_cols - GAP - PREVIEW_MIN_COLS - 1)
    if left < LEFT_MIN:
        return None  # Terminal demasiado estrecha: solo texto
    cols = min(max_cols, term_cols - left - GAP - 1)  # -1: la última columna salta de línea
    rows = min(max_rows, term_rows - RESERVED_ROWS)
    if rows < PREVIEW_MIN_ROWS:
        return None
    return PreviewLayout(left_width=left, col=left + GAP, cols=cols, rows=rows)


def fit_in_frame(img_w: int, img_h: int, frame: PreviewLayout, cell_aspect: float) -> PreviewLayout:
    """La imagen tan grande como quepa en `frame` sin deformarse (celdas de `cell_aspect`)."""
    aspect = max(0.5, cell_aspect)
    scale = min(frame.cols / img_w, frame.rows * aspect / img_h)
    cols = max(1, min(frame.cols, round(img_w * scale)))
    rows = max(1, min(frame.rows, math.ceil(img_h * scale / aspect)))
    return PreviewLayout(left_width=frame.left_width, col=frame.col, cols=cols, rows=rows)


def preview_layout(
    img_w: int,
    img_h: int,
    term_cols: int,
    term_rows: int,
    *,
    cell_aspect: float = 2.0,
    max_cols: int = PREVIEW_MAX_COLS,
    max_rows: int = PREVIEW_MAX_ROWS,
) -> PreviewLayout | None:
    """Tamaño de la vista previa que cabe a la derecha sin deformar la imagen (`None` si no)."""
    if img_w <= 0 or img_h <= 0:
        return None
    frame = preview_frame(term_cols, term_rows, max_cols=max_cols, max_rows=max_rows)
    return None if frame is None else fit_in_frame(img_w, img_h, frame, cell_aspect)


def _to_256(rgb: np.ndarray) -> np.ndarray:
    """Índice de la paleta xterm de 256 colores (cubo 6×6×6) más cercano."""
    q = np.clip(np.round(rgb.astype(np.float32) / 255.0 * 5.0), 0, 5).astype(np.int32)
    return 16 + 36 * q[..., 0] + 6 * q[..., 1] + q[..., 2]


def _sgr(color: np.ndarray, layer: int, truecolor: bool) -> str:
    """Color de texto (`layer=38`) o de fondo (`layer=48`)."""
    if truecolor:
        return f"\x1b[{layer};2;{color[0]};{color[1]};{color[2]}m"
    return f"\x1b[{layer};5;{int(color)}m"


def _best_quadrants(px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Para cada celda (4 píxeles), el reparto en dos colores que menos se aleja del original."""
    bits = np.array([1, 2, 4, 8])
    best_err = np.full(px.shape[:2], np.inf, dtype=np.float32)
    best = np.zeros(px.shape[:2], dtype=np.int32)
    fg = np.zeros(px.shape[:2] + (3,), dtype=np.float32)
    bg = np.zeros_like(fg)
    for mask in (15, *range(1, 15)):  # Primero el bloque lleno: un color liso no se parte
        sel = (mask & bits) > 0
        f = px[:, :, sel].mean(axis=2)
        err = ((px[:, :, sel] - f[:, :, None]) ** 2).sum(axis=(2, 3))
        b = f
        if not sel.all():
            b = px[:, :, ~sel].mean(axis=2)
            err = err + ((px[:, :, ~sel] - b[:, :, None]) ** 2).sum(axis=(2, 3))
        better = err < best_err - 1e-3
        best_err = np.where(better, err, best_err)
        best = np.where(better, mask, best)
        fg = np.where(better[..., None], f, fg)
        bg = np.where(better[..., None], b, bg)
    return best, fg, bg


def render_blocks(rgba: np.ndarray, *, truecolor: bool = True) -> list[str]:
    """Filas de texto con cuadrantes: cada celda pinta 2×2 píxeles con dos colores.

    `rgba` debe medir ya `(2·filas) × (2·columnas)`. Lo transparente deja ver el fondo.
    """
    h, w = rgba.shape[0] // 2 * 2, rgba.shape[1] // 2 * 2
    rows, cols = h // 2, w // 2
    cells = rgba[:h, :w].reshape(rows, 2, cols, 2, 4).transpose(0, 2, 1, 3, 4)
    cells = cells.reshape(rows, cols, 4, 4).astype(np.float32)
    px, solid = cells[..., :3], cells[..., 3] >= 128
    mask, fg, bg = _best_quadrants(px)
    # Celdas con partes transparentes: lo opaco en su color medio, lo demás sin pintar.
    count = solid.sum(axis=2)
    partial = count < 4
    solid_mask = (solid * np.array([1, 2, 4, 8])).sum(axis=2)
    partial_fg = (px * solid[..., None]).sum(axis=2) / np.maximum(count, 1)[..., None]
    mask = np.where(partial, solid_mask, mask)
    fg = np.where(partial[..., None], partial_fg, fg)
    fg8 = np.clip(fg.round(), 0, 255).astype(np.int32)
    bg8 = np.clip(bg.round(), 0, 255).astype(np.int32)
    if not truecolor:
        fg8, bg8 = _to_256(fg8), _to_256(bg8)
    lines: list[str] = []
    for y in range(rows):
        parts: list[str] = []
        for x in range(cols):
            m = int(mask[y, x])
            if m == 0:
                parts.append("\x1b[49m ")
            elif partial[y, x]:
                parts.append(f"\x1b[49m{_sgr(fg8[y, x], 38, truecolor)}{QUADRANTS[m]}")
            else:
                fg_code, bg_code = _sgr(fg8[y, x], 38, truecolor), _sgr(bg8[y, x], 48, truecolor)
                parts.append(f"{fg_code}{bg_code}{QUADRANTS[m]}")
        lines.append("".join(parts) + _RST)
    return lines


def render_ascii(rgba: np.ndarray) -> list[str]:
    """Filas de texto sin color: cada celda, un carácter según su brillo (`cols × filas`)."""
    rgb = rgba[..., :3].astype(np.float32)
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
    luma = np.where(rgba[..., 3] >= 128, luma, 0.0)
    top = len(_ASCII_RAMP) - 1
    idx = np.clip((luma * top).round().astype(np.int32), 0, top)
    return ["".join(_ASCII_RAMP[i] for i in row) for row in idx]


def kitty_image(png: bytes, cols: int, rows: int, image_id: int | None = None) -> str:
    """Secuencia del protocolo de kitty que coloca un PNG en `cols × rows` celdas.

    `q=2` evita que la terminal conteste (la respuesta acabaría escrita en la ruta) y `C=1`
    deja el cursor donde estaba. Con `image_id`, la imagen sustituye a la anterior de ese id en
    el mismo sitio (así se anima sin borrar antes y sin parpadeo).
    """
    import base64

    data = base64.standard_b64encode(png).decode("ascii")
    chunks = [data[i : i + 4096] for i in range(0, len(data), 4096)] or [""]
    out: list[str] = []
    for i, chunk in enumerate(chunks):
        more = 1 if i < len(chunks) - 1 else 0
        ident = f"i={image_id},p=1," if image_id is not None else ""
        head = f"a=T,f=100,q=2,C=1,{ident}c={cols},r={rows},m={more}" if i == 0 else f"m={more}"
        out.append(f"\x1b_G{head};{chunk}\x1b\\")
    return "".join(out)


def side_by_side(left: list[str], right: list[str], layout: PreviewLayout) -> list[str]:
    """Une el texto (izquierda, ya de `left_width` columnas como mucho) y la imagen en filas."""
    from curituber.app.tui import pad_line

    height = max(len(left), len(right))
    spacer = " " * (layout.col - layout.left_width)
    out: list[str] = []
    for i in range(height):
        text = pad_line(left[i] if i < len(left) else "", layout.left_width)
        out.append(f"{text}{spacer}{right[i]}" if i < len(right) else text.rstrip())
    return out
