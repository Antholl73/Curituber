"""Pedir la imagen de un personaje: escrita a mano, pegada o soltada en la terminal.

En una terminal de Linux o macOS la vista previa aparece a la derecha mientras se escribe la ruta
o nada más soltar el archivo, sin pulsar Enter; debajo se dice si la ruta sirve y por qué no.
En Windows, en pruebas o con la entrada redirigida se pide con `input()`, y la vista previa
(si hay terminal) sale tras Enter con una confirmación.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

from curituber.app.dropped_path import image_path_problem, normalize_dropped_path
from curituber.app.live_prompt import LineEditor, read_live_line, termios
from curituber.app.preview_panel import PreviewPanel
from curituber.app.term_caps import terminal_info
from curituber.app.term_preview import side_by_side
from curituber.app.tui import TerminalUI, truncate_ansi, visible_width


def _image_facts(path: Path) -> str:
    """`nombre · 604×900 px · 104 KB` (solo lee la cabecera de la imagen)."""
    from PIL import Image

    with Image.open(path) as header:
        w, h = header.size
    kib = path.stat().st_size / 1024
    weight = f"{kib / 1024:.1f} MB" if kib >= 1024 else f"{kib:.0f} KB"
    return f"{path.name} · {w}×{h} px · {weight}"


def _short_folder(folder: Path) -> str:
    """Carpeta con `~` en vez de la carpeta personal (cabe más en el recuadro)."""
    try:
        return "~" + os.sep + str(folder.relative_to(Path.home()))
    except ValueError:
        return str(folder)


def _text_width(ui: TerminalUI) -> int | None:
    """Ancho del recuadro sin pasarse de la terminal (los recuadros miden 60 como mínimo)."""
    if not ui.real_terminal:
        return None
    return max(24, min(ui.box_width(), terminal_info().cols - 1))


class _LiveScreen:
    """Recuadro arriba a la izquierda, vista previa arriba a la derecha y la ruta debajo."""

    def __init__(self, ui: TerminalUI, panel: PreviewPanel, title: str, intro: list[str]) -> None:
        self.ui, self.panel = ui, panel
        self.cols = panel.term.cols
        frame = panel.frame
        width = frame.left_width if frame else _text_width(ui)
        self.box = ui.render_box(title, intro, width=width)
        self.prompt_row = max(len(self.box), frame.rows if frame else 0) + 2
        self.prompt = ""
        self.path: Path | None = None
        self._checked: tuple[str, bool] | None = None  # Último texto revisado y si servía

    def _write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def start(self, prompt: str) -> None:
        self.prompt = prompt
        self.ui.clear()
        self._write("".join(f"\x1b[{i + 1};1H{line}" for i, line in enumerate(self.box)))

    def _status(self, message: str) -> None:
        line = truncate_ansi(f"  {message}", self.cols - 1) if message else ""
        self._write(f"\x1b[{self.prompt_row + 1};1H\x1b[2K{line}")

    def redraw(self, editor: LineEditor) -> None:
        """Escribe la ruta; si no cabe, se desplaza para que el cursor siempre se vea."""
        room = max(10, self.cols - visible_width(self.prompt) - 1)
        start = max(0, editor.pos - room + 1)
        shown = editor.chars[start : start + room]
        if start > 0:
            shown = ["…", *shown[1:]]
        col = visible_width(self.prompt) + editor.pos - start + 1
        row = self.prompt_row
        self._write(f"\x1b[{row};1H\x1b[2K{self.prompt}{''.join(shown)}\x1b[{row};{col}H")

    def check(self, text: str) -> bool:
        """Revisa la ruta escrita: vista previa y aviso si sirve; el motivo si no."""
        if self._checked is not None and self._checked[0] == text:
            return self._checked[1]
        path = normalize_dropped_path(text)
        problem = None if path is None else image_path_problem(path)
        ok = path is not None and problem is None
        if not ok:
            self._write(self.panel.clear(1))
        if path is None:
            self._status(self.ui.dim("Suelta aquí la imagen o escribe su ruta."))
        elif problem is not None:
            self._status(self.ui.dim(problem))
        else:
            facts = _image_facts(path)
            self._status(f"{self.ui.ok('✓')} {facts} · {self.ui.dim('Enter para usarla')}")
            try:
                self._write(self.panel.draw(path, 1))
            except (OSError, ValueError) as exc:  # La vista previa nunca impide importar
                self._status(
                    f"{self.ui.ok('✓')} {facts} · {self.ui.warn(f'sin vista previa: {exc}')}"
                )
        self.path = path if ok else None
        self._checked = (text, ok)
        return ok

    def submit(self, text: str) -> bool:
        """Enter: vacío vuelve atrás; una ruta que no sirve se explica y se sigue editando."""
        if not text.strip():
            self.path = None
            return True
        if self.check(text):
            return True
        problem = image_path_problem(normalize_dropped_path(text) or Path())
        self._status(f"{self.ui.err('✗')} {problem}")
        return False

    def finish(self) -> None:
        self._write(f"\x1b[{self.prompt_row + 2};1H\n")


def _live_pick(ui: TerminalUI, *, title: str, intro: list[str], prompt: str) -> Path | None:
    """Pide la ruta tecla a tecla, con la vista previa al día mientras se escribe."""
    screen = _LiveScreen(ui, PreviewPanel(ui), title, intro)
    screen.start(prompt)
    screen.check("")
    try:
        text = read_live_line(
            LineEditor(), redraw=screen.redraw, on_idle=screen.check, on_enter=screen.submit
        )
    finally:
        screen.finish()
    return screen.path if text is not None else None


def show_image_preview(ui: TerminalUI, panel: PreviewPanel, path: Path, title: str) -> None:
    """Recuadro con los datos de `path` y, a su derecha, la imagen (si la terminal deja)."""
    lines = [f"Imagen  : {_image_facts(path)}", f"Carpeta : {_short_folder(path.parent)}"]
    if panel.frame is None:
        if panel.mode != "off":
            lines.append(ui.dim("Vista previa: amplía la terminal para verla."))
        ui.emit_lines(ui.render_box(title, lines, width=_text_width(ui)))
        return
    shown = panel.render(path)
    box = ui.render_box(title, lines, width=panel.frame.left_width)
    ui.emit_lines(side_by_side(box, list(shown.lines) or [""] * shown.rows, panel.frame))
    if shown.graphic:  # kitty/sixel: encima de las filas vacías y el cursor vuelve abajo
        sys.stdout.write(f"\x1b7{panel.draw(path, 1)}\x1b8")
        sys.stdout.flush()


def pick_image(ui: TerminalUI, *, title: str, intro: list[str], prompt: str) -> Path | None:
    """Pide una imagen hasta que sirva; `None` si se deja vacío o se cancela."""
    if ui.real_terminal and termios is not None and sys.stdin.isatty():
        return _live_pick(ui, title=title, intro=intro, prompt=prompt)
    panel = PreviewPanel(ui)
    problem: str | None = None
    while True:
        ui.clear()
        lines = list(intro)
        if problem:
            retry = "Prueba otra vez o Enter para volver."
            lines.extend(("---", f"{ui.err('✗')} {problem}", retry))
        ui.emit_lines(ui.render_box(title, lines, width=_text_width(ui)))
        path = normalize_dropped_path(ui.ask_text(prompt))
        if path is None:
            return None
        problem = image_path_problem(path)
        if problem is not None:
            continue
        if not ui.interactive:
            return path
        ui.clear()
        try:
            show_image_preview(ui, panel, path, title)
        except (OSError, ValueError) as exc:  # La vista previa nunca impide importar
            ui.emit_lines([f"  {path.name} (sin vista previa: {exc})"])
        if ui.confirm("¿Usar esta imagen?", default=True):
            return path
