"""Componentes TUI ligeros (solo stdlib) con recuadros Unicode, flechas y portapapeles."""

from __future__ import annotations

import base64
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import os
import re
import shutil
import subprocess
import sys
import textwrap
from typing import Protocol
import unicodedata

from curituber.app.keys import (
    blocked_input,
    discard_pending_keys,
    has_raw_keyboard,
    keys_without_echo,
    read_key,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RST = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_CYAN = "\x1b[36m"
_BCYAN = "\x1b[1;96m"
_GREEN = "\x1b[1;32m"
_YELLOW = "\x1b[1;33m"
_RED = "\x1b[1;31m"
_SEL = "\x1b[7;1;36m"


def _enable_windows_ansi() -> bool:
    """Habilita secuencias ANSI VT100 en la consola nativa de Windows 10/11."""
    if sys.platform != "win32":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except (AttributeError, OSError):  # Consola sin API Win32 (p. ej. redirigida)
        return False


@dataclass(frozen=True)
class MenuItem:
    """Opción navegable con flechas (o cabecera de sección si `selectable=False`)."""

    value: str
    label: str
    key: str | None = None
    hint: str = ""
    selectable: bool = True


class SideAnimation(Protocol):
    """Algo que se redibuja solo junto a un menú (p. ej. el avatar girando a la derecha)."""

    interval: float  # Segundos entre fotogramas

    def draw(self, menu_lines: int) -> str:
        """Secuencia del fotograma siguiente para un menú de `menu_lines` filas."""
        ...


def menu_section(title: str) -> MenuItem:
    """Crea una cabecera de sección no seleccionable dentro de un recuadro de menú."""
    return MenuItem(value="", label=title, key=None, hint="", selectable=False)


def visible_width(text: str) -> int:
    """Ancho real en columnas de terminal, ignorando códigos ANSI y contando caracteres anchos."""
    clean = _ANSI_RE.sub("", text)
    width = 0
    for ch in clean:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def truncate_ansi(text: str, max_width: int) -> str:
    """Recorta `text` a `max_width` columnas preservando sufijo `…` si excede."""
    if visible_width(text) <= max_width:
        return text
    plain = _ANSI_RE.sub("", text)
    out: list[str] = []
    used = 0
    limit = max(1, max_width - 1)
    for ch in plain:
        cw = (
            0
            if unicodedata.combining(ch)
            else (2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1)
        )
        if used + cw > limit:
            break
        out.append(ch)
        used += cw
    return "".join(out) + "…"


def pad_line(text: str, width: int) -> str:
    """Ajusta `text` exactamente a `width` columnas visibles."""
    fitted = truncate_ansi(text, width)
    gap = max(0, width - visible_width(fitted))
    return fitted + (" " * gap)


def wrap_lines(text: str, width: int) -> list[str]:
    """Envuelve párrafos largos respetando saltos de línea para encajar dentro de un recuadro."""
    out: list[str] = []
    for para in text.splitlines():
        if not para.strip():
            out.append("")
        else:
            out.extend(textwrap.wrap(para, width=max(20, width), break_long_words=False))
    return out


def _clipboard_commands() -> tuple[tuple[str, list[str]], ...]:
    """Herramientas de portapapeles a probar, en orden, según el sistema operativo."""
    if sys.platform == "darwin":
        return (("pbcopy", ["pbcopy"]),)
    if sys.platform == "win32":
        return (
            ("clip", ["clip"]),
            (
                "powershell",
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Set-Clipboard -Value ([Console]::In.ReadToEnd())",
                ],
            ),
        )
    return (
        ("wl-copy", ["wl-copy"]),
        ("xclip", ["xclip", "-selection", "clipboard"]),
        ("xsel", ["xsel", "--clipboard", "--input"]),
    )


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copia al portapapeles con wl-copy/xclip/xsel, pbcopy o clip; si no hay, usa OSC 52."""
    data = text.encode("utf-8")
    for binary, args in _clipboard_commands():
        if shutil.which(binary) is None:
            continue
        try:
            # DEVNULL en stdout/stderr evita bloqueos con el proceso residente de wl-copy.
            res = subprocess.run(
                args,
                input=data,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            if res.returncode == 0:
                return True, binary
        except (OSError, subprocess.SubprocessError):  # Herramienta rota o colgada: probar otra
            continue

    if sys.stdout.isatty():
        b64 = base64.b64encode(data).decode("ascii")
        sys.stdout.write(f"\x1b]52;c;{b64}\a")
        sys.stdout.flush()
        return True, "OSC 52"
    return False, "sin herramienta de portapapeles"


class TerminalUI:
    """Motor de recuadros y selección por flechas con respaldo automático a texto plano."""

    def __init__(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        key_fn: Callable[[], str] | None = None,
    ) -> None:
        self._input = input_fn
        self._out = output_fn
        self._key_fn = key_fn
        is_tty = (
            input_fn is input
            and output_fn is print
            and sys.stdin.isatty()
            and sys.stdout.isatty()
            and has_raw_keyboard()
        )
        ansi_ok = _enable_windows_ansi() if is_tty else False
        self.interactive = key_fn is not None or is_tty
        self.use_color = is_tty and ansi_ok and not os.environ.get("NO_COLOR")
        self.kitty_images = False  # Hay imágenes kitty en pantalla que `clear()` debe borrar
        self.input_closed = False  # La entrada se acabó (tubería o archivo): no esperar más

    @property
    def real_terminal(self) -> bool:
        """True si se escribe en una terminal de verdad (no en pruebas ni en una tubería)."""
        return self.interactive and self._key_fn is None

    def busy(self) -> AbstractContextManager[None]:
        """Envuelve una carga o una ventana aparte: lo tecleado mientras tanto se tira.

        Así, los Enter pulsados durante la espera no contestan a la pregunta siguiente.
        """
        return blocked_input() if self.real_terminal else nullcontext()

    def _held_keys(self) -> AbstractContextManager[None]:
        """Teclas sin eco durante una pantalla, empezando con la cola vacía."""
        return keys_without_echo() if self.real_terminal else nullcontext()

    def style(self, text: str, code: str) -> str:
        """Aplica un color ANSI si la terminal lo admite (texto plano si no)."""
        return f"{code}{text}{_RST}" if self.use_color else text

    def ok(self, text: str) -> str:
        return self.style(text, _GREEN)

    def warn(self, text: str) -> str:
        return self.style(text, _YELLOW)

    def err(self, text: str) -> str:
        return self.style(text, _RED)

    def dim(self, text: str) -> str:
        return self.style(text, _DIM)

    def bold(self, text: str) -> str:
        return self.style(text, _BOLD)

    def box_width(self) -> int:
        """Ancho de los recuadros: se adapta a la terminal (60-94 columnas)."""
        if not self.interactive:
            return 76
        cols = shutil.get_terminal_size((84, 24)).columns
        return max(60, min(94, cols - 2))

    def clear(self) -> None:
        """Limpia la pantalla (solo en una terminal interactiva real)."""
        if self.real_terminal:
            if self.kitty_images:  # ED 2 no borra las imágenes kitty en todas las terminales
                sys.stdout.write("\x1b_Ga=d,q=2\x1b\\")
                self.kitty_images = False
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.flush()

    def render_box(
        self,
        title: str,
        lines: list[str],
        *,
        width: int | None = None,
        footer: str = "",
    ) -> list[str]:
        """Construye un recuadro Unicode redondeado con título integrado en el borde superior."""
        w = width or self.box_width()
        inner = max(20, w - 4)
        b = _CYAN if self.use_color else ""
        t = _BCYAN if self.use_color else ""
        r = _RST if self.use_color else ""

        title_clean = truncate_ansi(title, inner - 2) if title else ""
        if title_clean:
            title_vis = visible_width(title_clean)
            fill = max(1, w - 5 - title_vis)
            top = f"{b}╭─ {t}{title_clean}{r}{b} {'─' * fill}╮{r}"
        else:
            top = f"{b}╭{'─' * (w - 2)}╮{r}"

        out = [top]
        for line in lines:
            if line == "---":
                out.append(f"{b}├{'─' * (w - 2)}┤{r}")
            else:
                out.append(f"{b}│{r} {pad_line(line, inner)} {b}│{r}")

        if footer:
            foot_clean = truncate_ansi(footer, inner - 2)
            foot_vis = visible_width(foot_clean)
            fill = max(1, w - 5 - foot_vis)
            out.append(f"{b}╰─ {_DIM if self.use_color else ''}{foot_clean}{r}{b} {'─' * fill}╯{r}")
        else:
            out.append(f"{b}╰{'─' * (w - 2)}╯{r}")
        return out

    def emit_lines(self, lines: list[str]) -> None:
        """Escribe las líneas de una vez (o una a una por `output_fn` en pruebas)."""
        if self.interactive and self._key_fn is None:
            sys.stdout.write("\n".join(lines) + "\n")
            sys.stdout.flush()
        else:
            for line in lines:
                self._out(line)

    def ask_text(self, prompt: str) -> str:
        """Pide un texto; Ctrl+C o fin de entrada cuentan como respuesta vacía.

        En una terminal se tira antes lo tecleado durante la última espera.
        """
        if self.real_terminal:
            discard_pending_keys()
        try:
            return self._input(prompt).strip()
        except EOFError:
            self.input_closed = True
            self._out("")
            return ""
        except KeyboardInterrupt:
            self._out("")
            return ""

    def confirm(self, prompt: str, *, default: bool = False) -> bool:
        """Pregunta sí/no; Enter sin texto devuelve `default`."""
        hint = "[S/n]" if default else "[s/N]"
        ans = self.ask_text(f"  {prompt} {hint}: ").lower()
        if not ans:
            return default
        return ans in ("s", "si", "sí", "y", "yes")

    def pause(self, message: str = "Pulsa Enter para continuar...") -> None:
        """Espera una tecla antes de seguir (no hace nada en modo texto)."""
        if not self.interactive:
            return
        self.emit_lines(["", f"  {self.dim(message)}"])
        with self._held_keys():
            while not (self._key_fn or read_key)():  # Las teclas ignoradas no cuentan
                pass

    def select(
        self,
        title: str,
        items: list[MenuItem],
        *,
        header_boxes: list[list[str]] | None = None,
        preview_fn: Callable[[MenuItem, int], list[str]] | None = None,
        initial: int = 0,
        cancel_value: str | None = None,
        allow_left_right: bool = False,
        footer: str = "↑/↓ mover · Enter elegir · número/atajo · Esc volver",
        prompt_text: str = "  Opción: ",
        width: int | None = None,
        animation: SideAnimation | None = None,
    ) -> tuple[str | None, str]:
        """Muestra una lista navegable con flechas (o prompt de texto en modo no interactivo).

        Devuelve `(valor_elegido, accion)`; `accion` es `'ENTER'`, `'LEFT'`, `'RIGHT'` o `'ESC'`
        (o `'RAW'` si en modo texto se escribió algo que no es ninguna opción). `width` fija el
        ancho del recuadro; `animation` se redibuja a la derecha mientras se espera una tecla
        (solo en una terminal real).
        """
        selectable_idxs = [i for i, it in enumerate(items) if it.selectable]
        if not selectable_idxs:
            return cancel_value, "ESC"

        if not self.interactive:
            for box in header_boxes or []:
                self.emit_lines(box)
            menu_lines = [self._format_plain_item(it) for it in items]
            self.emit_lines(self.render_box(title, menu_lines))
            raw = self.ask_text(prompt_text).lower()
            if not raw:
                return cancel_value, "ESC"
            for i in selectable_idxs:
                it = items[i]
                if (it.key is not None and raw == it.key.lower()) or raw == it.value.lower():
                    return it.value, "ENTER"
            return raw, "RAW"

        # `initial` puede apuntar al índice de un elemento seleccionable o al índice de `items`.
        if 0 <= initial < len(items) and items[initial].selectable:
            pos = selectable_idxs.index(initial)
        else:
            pos = max(0, min(initial, len(selectable_idxs) - 1))
        read_fn = self._key_fn or read_key
        hide_cursor = self.real_terminal
        if not self.real_terminal:
            animation = None
        if hide_cursor:
            sys.stdout.write("\x1b[?25l")
            sys.stdout.flush()
        try:
            # Teclas sin eco toda la pantalla: lo pulsado mientras se dibuja no se pierde, y lo
            # tecleado antes de abrirla (durante una carga) no elige nada.
            with self._held_keys():
                while True:
                    idx = selectable_idxs[pos]
                    w = width or self.box_width()
                    inner = w - 4
                    label_w = self._hint_column(items, inner)
                    frame: list[str] = []
                    for box in header_boxes or []:
                        frame.extend(box)
                    rows = [
                        self._format_interactive_item(it, i == idx, inner, label_w)
                        for i, it in enumerate(items)
                    ]
                    frame.extend(self.render_box(title, rows, width=w, footer=footer))
                    if preview_fn is not None:
                        frame.extend(preview_fn(items[idx], w))
                    self.clear()
                    self.emit_lines(frame)

                    while True:  # Hasta que una tecla cambie algo: así no se redibuja en balde
                        key = (
                            read_fn() if animation is None else self._animate(animation, len(frame))
                        )
                        if key == "UP":
                            pos = (pos - 1) % len(selectable_idxs)
                        elif key == "DOWN":
                            pos = (pos + 1) % len(selectable_idxs)
                        elif key == "HOME":
                            pos = 0
                        elif key == "END":
                            pos = len(selectable_idxs) - 1
                        elif key in ("ENTER", " "):
                            return items[idx].value, "ENTER"
                        elif allow_left_right and key in ("LEFT", "RIGHT"):
                            return items[idx].value, key
                        elif key in ("ESC", "CTRL_C"):
                            return cancel_value, "ESC"
                        elif len(key) == 1:
                            for i in selectable_idxs:
                                it = items[i]
                                if it.key is not None and key.lower() == it.key.lower():
                                    return it.value, "ENTER"
                        if selectable_idxs[pos] != idx:
                            break
        finally:
            if hide_cursor:
                sys.stdout.write("\x1b[?25h")
                sys.stdout.flush()

    def _animate(self, animation: SideAnimation, menu_lines: int) -> str:
        """Redibuja `animation` hasta que se pulse una tecla y la devuelve."""
        while True:
            seq = animation.draw(menu_lines)
            if seq:
                sys.stdout.write(seq)
                sys.stdout.flush()
            key = read_key(animation.interval)
            if key:
                return key

    def _format_plain_item(self, item: MenuItem) -> str:
        """Opción en modo texto: `[tecla] etiqueta  (pista)`."""
        if not item.selectable:
            return "---" if item.label == "---" else f"  {self.bold(item.label)}"
        prefix = f"[{item.key}] " if item.key is not None else " -  "
        hint = f"  ({item.hint})" if item.hint else ""
        return f"{prefix}{item.label}{hint}"

    @staticmethod
    def _hint_column(items: list[MenuItem], inner: int) -> int:
        """Ancho de etiqueta para que las pistas de una lista empiecen todas en la misma columna.

        Se deja sitio para que la pista se lea (unas 24 columnas); las etiquetas más largas
        simplemente la empujan.
        """
        widths = [visible_width(it.label) for it in items if it.selectable and it.hint]
        if not widths:
            return 0
        return min(max(widths), max(16, inner - 8 - 24))

    def _format_interactive_item(
        self, item: MenuItem, selected: bool, inner: int, label_w: int = 0
    ) -> str:
        """Opción en modo flechas; la seleccionada va resaltada con `▸`."""
        if not item.selectable:
            if item.label == "---":
                return "---"
            return f"  {self.dim(item.label)}"
        key_tag = f"[{item.key}] " if item.key is not None else "    "
        gap = " " * max(2, label_w - visible_width(item.label) + 2)
        hint_txt = f"{gap}{item.hint}" if item.hint else ""
        if selected:
            raw = f"▸ {key_tag}{item.label}{hint_txt}"
            padded = pad_line(raw, inner)
            return f"{_SEL}{padded}{_RST}" if self.use_color else padded
        key_s = self.dim(key_tag) if key_tag.strip() else key_tag
        hint_s = self.dim(hint_txt) if hint_txt else ""
        return f"  {key_s}{item.label}{hint_s}"
