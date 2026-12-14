"""Componentes TUI ligeros (solo stdlib) con recuadros Unicode, flechas y portapapeles."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import os
import re
import select
import shutil
import subprocess
import sys
import textwrap
import time
from typing import Protocol
import unicodedata

try:
    import termios
    import tty
except ImportError:  # Windows
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # Linux / macOS
    msvcrt = None  # type: ignore[assignment]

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


def _read_key_windows(timeout: float | None = None) -> str:
    """Lee teclas y flechas en consola de Windows usando `msvcrt` ("" si pasa `timeout`)."""
    assert msvcrt is not None
    if timeout is not None:
        end = time.monotonic() + timeout
        while not msvcrt.kbhit():
            if time.monotonic() >= end:
                return ""
            time.sleep(0.01)
    ch = msvcrt.getwch()
    if ch in ("\r", "\n"):
        return "ENTER"
    if ch == "\x03":
        return "CTRL_C"
    if ch == "\x1b":
        return "ESC"
    if ch == "\x08":
        return "BACKSPACE"
    if ch in ("\x00", "\xe0"):
        code = msvcrt.getwch()
        return {
            "H": "UP",
            "P": "DOWN",
            "K": "LEFT",
            "M": "RIGHT",
            "G": "HOME",
            "O": "END",
        }.get(code, "")
    return ch


@contextmanager
def keys_without_echo() -> Iterator[None]:
    """Deja la terminal en modo cbreak todo el rato (sin eco ni huecos entre tecla y tecla).

    Hace falta al animar: entre dos lecturas, una tecla pulsada se escribiría en pantalla.
    """
    if termios is None or tty is None or not sys.stdin.isatty():
        yield
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def read_key_tty() -> str:
    """Lee una tecla en modo cbreak decodificando flechas, Enter, Esc y atajos (Linux/macOS/Win)."""
    if msvcrt is not None and sys.platform == "win32":
        return _read_key_windows()
    if termios is None or tty is None:
        return "ESC"
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return _decode_key(fd)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def read_key_waiting(timeout: float) -> str:
    """Como `read_key_tty`, pero "" si no se pulsa nada en `timeout` segundos.

    Va dentro de `keys_without_echo`: no cambia el modo de la terminal, porque al hacerlo
    (`tty.setcbreak`) se tiran las teclas que llegaron mientras se dibujaba.
    """
    if msvcrt is not None and sys.platform == "win32":
        return _read_key_windows(timeout)
    if termios is None:
        return "ESC"
    fd = sys.stdin.fileno()
    if not select.select([fd], [], [], timeout)[0]:
        return ""
    return _decode_key(fd)


def _decode_key(fd: int) -> str:
    """Lee y traduce una tecla de `fd`, que ya está en modo cbreak."""
    ch = os.read(fd, 1)
    if not ch:
        return "ESC"
    if ch in (b"\r", b"\n"):
        return "ENTER"
    if ch == b"\x03":
        return "CTRL_C"
    if ch in (b"\x7f", b"\x08"):
        return "BACKSPACE"
    if ch == b"\x1b":
        # Esperar brevemente para distinguir Esc suelto de secuencia de flechas (\x1b[A).
        if not select.select([fd], [], [], 0.03)[0]:
            return "ESC"
        nxt = os.read(fd, 1)
        if nxt in (b"[", b"O") and select.select([fd], [], [], 0.03)[0]:
            code = os.read(fd, 1)
            arrows = {b"A": "UP", b"B": "DOWN", b"C": "RIGHT", b"D": "LEFT"}
            if code in arrows:
                return arrows[code]
            if code == b"H":
                return "HOME"
            if code == b"F":
                return "END"
            # Descartar secuencias extendidas (PgUp/Del: \x1b[5~)
            while select.select([fd], [], [], 0.005)[0]:
                if os.read(fd, 1) in (b"~", b"A", b"B", b"C", b"D"):
                    break
        return "ESC"
    return ch.decode("utf-8", errors="ignore")  # `ignore` nunca lanza: bytes sueltos -> ""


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
        has_raw_kbd = termios is not None or (msvcrt is not None and sys.platform == "win32")
        is_tty = (
            input_fn is input
            and output_fn is print
            and sys.stdin.isatty()
            and sys.stdout.isatty()
            and has_raw_kbd
        )
        ansi_ok = _enable_windows_ansi() if is_tty else False
        self.interactive = key_fn is not None or is_tty
        self.use_color = is_tty and ansi_ok and not os.environ.get("NO_COLOR")
        self.kitty_images = False  # Hay imágenes kitty en pantalla que `clear()` debe borrar

    @property
    def real_terminal(self) -> bool:
        """True si se escribe en una terminal de verdad (no en pruebas ni en una tubería)."""
        return self.interactive and self._key_fn is None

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
        """Pide un texto; Ctrl+C o fin de entrada cuentan como respuesta vacía."""
        try:
            return self._input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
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
        read_fn = self._key_fn or read_key_tty
        read_fn()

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
        idx = selectable_idxs[pos]
        read_fn = self._key_fn or read_key_tty
        hide_cursor = self._key_fn is None
        if not self.real_terminal:
            animation = None
        if hide_cursor:
            sys.stdout.write("\x1b[?25l")
            sys.stdout.flush()
        # Al animar, la terminal se queda en cbreak todo el rato: si no, se perderían teclas.
        held = keys_without_echo() if animation is not None else nullcontext()
        try:
            with held:
                while True:
                    idx = selectable_idxs[pos]
                    w = width or self.box_width()
                    inner = w - 4
                    frame: list[str] = []
                    for box in header_boxes or []:
                        frame.extend(box)
                    rows = [
                        self._format_interactive_item(it, i == idx, inner)
                        for i, it in enumerate(items)
                    ]
                    frame.extend(self.render_box(title, rows, width=w, footer=footer))
                    if preview_fn is not None:
                        frame.extend(preview_fn(items[idx], w))
                    self.clear()
                    self.emit_lines(frame)

                    key = read_fn() if animation is None else self._animate(animation, len(frame))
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
                        low = key.lower()
                        for i in selectable_idxs:
                            it = items[i]
                            if it.key is not None and low == it.key.lower():
                                return it.value, "ENTER"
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
            key = read_key_waiting(animation.interval)
            if key:
                return key

    def _format_plain_item(self, item: MenuItem) -> str:
        """Opción en modo texto: `[tecla] etiqueta  (pista)`."""
        if not item.selectable:
            return "---" if item.label == "---" else f"  {self.bold(item.label)}"
        prefix = f"[{item.key}] " if item.key is not None else " -  "
        hint = f"  ({item.hint})" if item.hint else ""
        return f"{prefix}{item.label}{hint}"

    def _format_interactive_item(self, item: MenuItem, selected: bool, inner: int) -> str:
        """Opción en modo flechas; la seleccionada va resaltada con `▸`."""
        if not item.selectable:
            if item.label == "---":
                return "---"
            return f"  {self.dim(item.label)}"
        key_tag = f"[{item.key}] " if item.key is not None else "    "
        hint_txt = f"  {item.hint}" if item.hint else ""
        if selected:
            raw = f"▸ {key_tag}{item.label}{hint_txt}"
            padded = pad_line(raw, inner)
            return f"{_SEL}{padded}{_RST}" if self.use_color else padded
        key_s = self.dim(key_tag) if key_tag.strip() else key_tag
        hint_s = self.dim(hint_txt) if hint_txt else ""
        return f"  {key_s}{item.label}{hint_s}"
