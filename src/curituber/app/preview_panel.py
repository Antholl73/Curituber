"""Panel de vista previa: escala la imagen, la dibuja en una posición fija y la borra.

Se usa mientras se escribe la ruta, así que guarda lo ya calculado por archivo: volver a una
ruta ya vista no vuelve a abrir la imagen.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from curituber.app.term_caps import TermInfo, detect_preview_mode, terminal_info
from curituber.app.term_preview import (
    PREVIEW_MAX_ROWS,
    PreviewLayout,
    fit_in_frame,
    kitty_image,
    preview_frame,
    render_ascii,
    render_blocks,
)
from curituber.app.tui import TerminalUI

if TYPE_CHECKING:
    from PIL import Image

_KITTY_DELETE = "\x1b_Ga=d,q=2\x1b\\"


@dataclass(frozen=True)
class RenderedPreview:
    """Vista previa lista para escribir: filas de texto o una secuencia gráfica."""

    size: tuple[int, int]  # Tamaño original de la imagen en píxeles
    cols: int
    rows: int
    lines: tuple[str, ...] = ()
    graphic: str = ""


def _load_rgba(path: Path) -> tuple[Image.Image, tuple[int, int]]:
    """Imagen girada según EXIF, en RGBA y ya reducida, más su tamaño original."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        size = opened.size
        opened.draft("RGB", (512, 512))  # JPEG: decodifica ya reducido (mucho más rápido)
        image = ImageOps.exif_transpose(opened).convert("RGBA")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return image, size


def encode_image(
    image: Image.Image,
    lay: PreviewLayout,
    mode: str,
    term: TermInfo,
    *,
    kitty_id: int | None = None,
    erase: bool = False,
) -> tuple[tuple[str, ...], str]:
    """Imagen lista para la terminal en `lay.cols × lay.rows` celdas: (filas de texto, gráfico).

    En modo texto (cuadrantes o ASCII) solo hay filas; con kitty o sixel, solo la secuencia
    gráfica. `kitty_id` y `erase` sirven para animar: cada fotograma tapa el anterior.
    """
    from PIL import Image as PILImage

    lanczos = PILImage.Resampling.LANCZOS
    if mode == "ascii":
        px = np.asarray(image.resize((lay.cols, lay.rows), lanczos), dtype=np.uint8)
        return tuple(render_ascii(px)), ""
    if mode in ("kitty", "sixel"):
        cw, ch = (term.cell_w, term.cell_h) if term.cell_w else (10, 20)
        small = image.resize((lay.cols * cw, lay.rows * ch), lanczos)
        if mode == "kitty":
            buf = BytesIO()
            small.save(buf, format="PNG")
            return (), kitty_image(buf.getvalue(), lay.cols, lay.rows, kitty_id)
        from curituber.app.term_sixel import encode_sixel

        return (), encode_sixel(np.asarray(small, dtype=np.uint8), erase=erase)
    px = np.asarray(image.resize((lay.cols * 2, lay.rows * 2), lanczos), dtype=np.uint8)
    return tuple(render_blocks(px, truecolor=mode == "truecolor")), ""


class PreviewPanel:
    """Vista previa a la derecha del texto, con el mejor modo que admita la terminal."""

    def __init__(self, ui: TerminalUI, *, max_rows: int = PREVIEW_MAX_ROWS) -> None:
        self._ui = ui
        self.mode = detect_preview_mode(use_color=ui.use_color) if ui.real_terminal else "off"
        self.term = terminal_info()
        if self.mode == "sixel" and self.term.cell_w <= 0:
            self.mode = "truecolor"  # Sin el tamaño en píxeles de la celda no encajaría
        self.frame = (
            None
            if self.mode == "off"
            else preview_frame(self.term.cols, self.term.rows, max_rows=max_rows)
        )
        self._cache: dict[tuple[Path, float], RenderedPreview] = {}
        self._shown = False

    @property
    def enabled(self) -> bool:
        return self.frame is not None

    def render(self, path: Path) -> RenderedPreview:
        """Calcula la vista previa de `path` (o la toma del caché)."""
        key = (path, path.stat().st_mtime)
        if key in self._cache:
            return self._cache[key]
        image, size = _load_rgba(path)
        frame = self.frame or PreviewLayout(0, 0, 1, 1)
        aspect = self.term.cell_aspect if self.mode in ("kitty", "sixel") else 2.0
        lay = fit_in_frame(image.width, image.height, frame, aspect)
        lines, seq = encode_image(image, lay, self.mode, self.term)
        out = RenderedPreview(size, lay.cols, lay.rows, lines=lines, graphic=seq)
        self._cache[key] = out
        return out

    def clear(self, row: int) -> str:
        """Secuencia que borra lo que hubiera en el hueco del panel (fila `row`, desde 1)."""
        if not self._shown or self.frame is None:
            return ""
        self._shown = False
        out = _KITTY_DELETE if self.mode == "kitty" else ""
        blank = " " * self.frame.cols
        for i in range(self.frame.rows):
            out += f"\x1b[{row + i};{self.frame.col + 1}H\x1b[0m{blank}"
        return out

    def draw(self, path: Path, row: int) -> str:
        """Secuencia que dibuja `path` en el panel desde la fila `row` (borra lo anterior)."""
        if self.frame is None:
            return ""
        shown = self.render(path)
        out = self.clear(row)
        col = self.frame.col + 1
        if shown.graphic:
            out += f"\x1b[{row};{col}H{shown.graphic}"
            self._ui.kitty_images = self._ui.kitty_images or self.mode == "kitty"
        else:
            for i, line in enumerate(shown.lines):
                out += f"\x1b[{row + i};{col}H{line}"
        self._shown = True
        return out
