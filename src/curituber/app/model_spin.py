"""El avatar actual dando vueltas, pequeño, a la derecha del menú principal.

Los fotogramas salen de `spin_cache` (renderizados en otro proceso) y se dibujan con lo mismo que
la vista previa de imágenes: kitty, sixel, cuadrantes de color o ASCII. Cada fotograma ocupa
siempre las mismas celdas y tapa entero al anterior, así que no hace falta borrar entre uno y otro
(sin parpadeo). Cada fotograma se prepara la primera vez que se muestra y se guarda.
Si algo falla, el menú sigue igual, solo que sin el avatar.
"""

from __future__ import annotations

from pathlib import Path
import sys

from curituber.app.preview_panel import encode_image
from curituber.app.spin_cache import SpinJob
from curituber.app.term_caps import TermInfo, detect_preview_mode, terminal_info
from curituber.app.term_preview import GAP, PreviewLayout, fit_in_frame
from curituber.app.tui import TerminalUI
from curituber.assets.mannequin import ensure_default_mannequin

SPIN_MAX_COLS = 24  # Pequeño: el menú manda
SPIN_MAX_ROWS = 16
SPIN_INTERVAL_S = 0.1  # 36 fotogramas → una vuelta cada 3,6 s
MENU_MIN_WIDTH = 60  # Los recuadros del menú no se estrechan más que esto
KITTY_SPIN_ID = 7349011  # Id fijo: cada fotograma sustituye al anterior
_KITTY_FREE = f"\x1b_Ga=d,d=I,i={KITTY_SPIN_ID},q=2\x1b\\"


def spin_area(term: TermInfo, box_width: int, menu_lines: int) -> PreviewLayout | None:
    """Hueco para el avatar a la derecha de un menú de `menu_lines` filas (`None` si no cabe)."""
    left = min(box_width, term.cols - GAP - SPIN_MAX_COLS - 1)
    if left < MENU_MIN_WIDTH or menu_lines >= term.rows:  # Si la pantalla se desplaza, no
        return None
    return PreviewLayout(left, left + GAP, SPIN_MAX_COLS, min(SPIN_MAX_ROWS, menu_lines))


class SpinPanel:
    """Animación lateral para `TerminalUI.select`: un fotograma nuevo en cada `draw`."""

    interval = SPIN_INTERVAL_S

    def __init__(self, ui: TerminalUI, job: SpinJob) -> None:
        self._ui = ui
        self.job = job
        self.mode = detect_preview_mode(use_color=ui.use_color)
        self._term = terminal_info()
        if self.mode == "sixel" and self._term.cell_w <= 0:
            self.mode = "truecolor"  # Sin el tamaño en píxeles de la celda no encajaría
        self._spot: tuple[int, PreviewLayout] | None = None  # Fila de arriba y celdas
        self._encoded: dict[int, tuple[tuple[str, ...], str]] = {}
        self._index = 0

    def menu_width(self, menu_lines: int) -> int | None:
        """Ancho del menú de `menu_lines` filas junto al avatar (`None`: menú normal, sin él)."""
        if self.mode == "off" or self.job.failed:
            return None
        term = terminal_info()
        if term != self._term:  # La terminal cambió de tamaño: preparar de nuevo
            self._term, self._spot = term, None
            self._encoded.clear()
        area = spin_area(term, self._ui.box_width(), menu_lines)
        return None if area is None else area.left_width

    def _place(self, width: int, height: int, menu_lines: int) -> tuple[int, PreviewLayout] | None:
        """Fila de arriba y celdas del avatar: centrado en su hueco y a media altura del menú."""
        area = spin_area(self._term, self._ui.box_width(), menu_lines)
        if area is None:
            return None
        aspect = self._term.cell_aspect if self.mode in ("kitty", "sixel") else 2.0
        lay = fit_in_frame(width, height, area, aspect)
        col = area.col + (area.cols - lay.cols) // 2
        spot = (
            (menu_lines - lay.rows) // 2,
            PreviewLayout(area.left_width, col, lay.cols, lay.rows),
        )
        if spot != self._spot:
            self._spot = spot
            self._encoded.clear()
        return spot

    def draw(self, menu_lines: int) -> str:
        """Secuencia que pinta el fotograma siguiente junto a un menú de `menu_lines` filas."""
        from PIL import Image

        frames = self.job.frames()
        if not frames:
            return ""
        h, w = frames[0].shape[:2]
        spot = self._place(w, h, menu_lines)
        if spot is None:
            return ""
        top, lay = spot
        i = self._index % len(frames)
        self._index += 1
        if i not in self._encoded:
            img = Image.fromarray(frames[i], "RGBA")
            self._encoded[i] = encode_image(
                img, lay, self.mode, self._term, kitty_id=KITTY_SPIN_ID, erase=True
            )
        lines, graphic = self._encoded[i]
        top, col = top + 1, lay.col + 1
        if graphic:
            self._ui.kitty_images = self._ui.kitty_images or self.mode == "kitty"
            body = f"\x1b[{top};{col}H{graphic}"
        else:
            body = "".join(f"\x1b[{top + r};{col}H{line}" for r, line in enumerate(lines))
        return f"\x1b7{body}\x1b8"  # El cursor vuelve a donde estaba

    def close(self) -> str:
        """Para el render pendiente y libera la imagen en la terminal (kitty)."""
        self.job.close()
        return _KITTY_FREE if self.mode == "kitty" else ""


class MenuSpin:
    """Avatar del menú principal: elige el modelo actual y nunca rompe el menú."""

    def __init__(self, ui: TerminalUI, cache_dir: Path | None = None) -> None:
        self._ui = ui
        self._cache_dir = cache_dir
        self._panel: SpinPanel | None = None

    def panel_for(self, glb: Path | None, menu_lines: int) -> tuple[SpinPanel, int] | None:
        """Panel del avatar `glb` (el maniquí si es `None`) y el ancho que le deja al menú.

        `None` si no se puede mostrar: no es una terminal, no cabe, no dibuja imágenes o falló.
        """
        if not self._ui.real_terminal:
            return None
        try:
            target = glb if glb is not None else ensure_default_mannequin(self._cache_dir)
            if self._panel is None or self._panel.job.glb != target:
                self.close()
                self._panel = SpinPanel(self._ui, SpinJob(target, self._cache_dir))
            width = self._panel.menu_width(menu_lines)
            return None if width is None else (self._panel, width)
        except Exception:  # noqa: BLE001 - sin avatar girando el menú funciona igual
            return None

    def close(self) -> None:
        if self._panel is not None:
            seq = self._panel.close()
            self._panel = None
            if seq:
                sys.stdout.write(seq)
                sys.stdout.flush()
