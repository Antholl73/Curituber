"""Línea de texto editable que avisa mientras se escribe (para la vista previa en vivo).

`input()` no devuelve nada hasta pulsar Enter; aquí se lee tecla a tecla y, cuando se deja de
escribir un momento o se pega una ruta (las terminales la mandan como "pegado entre
corchetes"), se avisa a la pantalla para que actualice la vista previa. Teclas: ← → Inicio Fin,
Retroceso, Supr, Ctrl+U/K/W, Tab completa la ruta, Enter acepta y Esc o Ctrl+C cancelan.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable
import glob
import os
import re
import select
import sys

from curituber.app.pasted_path import first_pasted_line

try:
    import termios
except ImportError:  # Windows: se usa `input()` y la vista previa sale tras Enter
    termios = None  # type: ignore[assignment]

_PASTE_START, _PASTE_END = "\x1b[200~", "\x1b[201~"
_CSI = re.compile(r"\x1b\[([0-9;?]*)([ -/]*)([@-~])")
_SS3 = re.compile(r"\x1bO([A-Za-z])")
_CSI_KEYS = {"D": "left", "C": "right", "H": "home", "F": "end", "1~": "home", "4~": "end"}
_CSI_KEYS |= {"7~": "home", "8~": "end", "3~": "delete"}


class LineEditor:
    """Texto y cursor de una línea; `feed` aplica lo leído y devuelve las acciones."""

    def __init__(self, text: str = "") -> None:
        self.chars = list(text)
        self.pos = len(self.chars)
        self._pending = ""  # Secuencia de escape cortada entre dos lecturas
        self._paste: list[str] | None = None

    @property
    def text(self) -> str:
        return "".join(self.chars)

    @property
    def waiting_escape(self) -> bool:
        """Hay un Esc suelto que puede ser la tecla Esc o el inicio de una secuencia."""
        return self._pending == "\x1b"

    def set_text(self, text: str) -> None:
        self.chars, self.pos = list(text), len(text)

    def _insert(self, text: str) -> None:
        self.chars[self.pos : self.pos] = list(text)
        self.pos += len(text)

    def _end_paste(self, text: str) -> None:
        """Lo pegado: solo la primera ruta (sin cabeceras del gestor de archivos)."""
        self._insert(first_pasted_line(text))

    def _key(self, name: str) -> None:
        if name == "left":
            self.pos = max(0, self.pos - 1)
        elif name == "right":
            self.pos = min(len(self.chars), self.pos + 1)
        elif name == "home":
            self.pos = 0
        elif name == "end":
            self.pos = len(self.chars)
        elif name == "delete" and self.pos < len(self.chars):
            del self.chars[self.pos]

    def _control(self, ch: str) -> str | None:
        """Teclas de control; devuelve una acción (`enter`, `cancel`, `tab`) si la hay."""
        if ch in "\r\n":
            return "enter"
        if ch == "\x03" or (ch == "\x04" and not self.chars):
            return "cancel"
        if ch == "\t":
            return "tab"
        if ch in "\x7f\x08" and self.pos > 0:
            self.pos -= 1
            del self.chars[self.pos]
        elif ch == "\x04":
            self._key("delete")
        elif ch == "\x01":
            self.pos = 0
        elif ch == "\x05":
            self.pos = len(self.chars)
        elif ch == "\x15":  # Ctrl+U: borra hasta el principio
            del self.chars[: self.pos]
            self.pos = 0
        elif ch == "\x0b":  # Ctrl+K: borra hasta el final
            del self.chars[self.pos :]
        elif ch == "\x17":  # Ctrl+W: borra la palabra anterior
            start = self.pos
            while start > 0 and self.chars[start - 1] in " /":
                start -= 1
            while start > 0 and self.chars[start - 1] not in " /":
                start -= 1
            del self.chars[start : self.pos]
            self.pos = start
        return None

    def feed(self, data: str) -> list[str]:
        """Aplica lo leído del teclado; devuelve acciones en orden (`enter`, `cancel`, `tab`)."""
        data, self._pending = self._pending + data, ""
        actions: list[str] = []
        i = 0
        while i < len(data):
            if self._paste is not None:
                end = data.find(_PASTE_END, i)
                if end < 0:
                    tail = data[i:]
                    cut = next((k for k in range(1, 6) if _PASTE_END.startswith(tail[-k:])), 0)
                    self._paste.append(tail[: len(tail) - cut] if cut else tail)
                    self._pending = tail[len(tail) - cut :] if cut else ""
                    return actions
                self._paste.append(data[i:end])
                self._end_paste("".join(self._paste))
                self._paste, i = None, end + len(_PASTE_END)
                continue
            ch = data[i]
            if ch == "\x1b":
                rest = data[i:]
                if rest.startswith(_PASTE_START):
                    self._paste, i = [], i + len(_PASTE_START)
                    continue
                match = _CSI.match(rest) or _SS3.match(rest)
                if match:
                    code = match.group(0)[2:]
                    self._key(_CSI_KEYS.get(code, _CSI_KEYS.get(code[-1:], "")))
                    i += match.end()
                    continue
                if len(rest) == 1 or (rest[1] in "[O" and len(rest) < 8):
                    self._pending = rest  # Esc suelto o secuencia a medias: esperar más
                    return actions
                i += 2  # Alt+tecla u otra secuencia rara: se ignora
                continue
            if ch < " " or ch == "\x7f":
                action = self._control(ch)
                if action:
                    actions.append(action)
            else:
                self._insert(ch)
            i += 1
        return actions

    def flush_escape(self) -> list[str]:
        """Tras una pausa, un Esc suelto es la tecla Esc: cancelar."""
        if self._pending == "\x1b":
            self._pending = ""
            return ["cancel"]
        return []


def complete_path(text: str) -> str:
    """Completa la ruta como Tab en la shell: hasta donde coinciden todas las opciones."""
    if not text or text[0] in "'\"" or text.startswith("file:"):
        return text
    if os.sep != "\\" and "\\" in text:
        return text
    found = sorted(glob.glob(glob.escape(os.path.expanduser(text)) + "*"))
    if not found:
        return text
    common = os.path.commonprefix(found)
    if len(found) == 1 and os.path.isdir(common):
        common += os.sep
    if text.startswith("~") and common.startswith(os.path.expanduser("~")):
        common = "~" + common[len(os.path.expanduser("~")) :]
    return common if len(common) >= len(text) else text


def read_live_line(
    editor: LineEditor,
    *,
    redraw: Callable[[LineEditor], None],
    on_idle: Callable[[str], None],
    on_enter: Callable[[str], bool],
    idle_s: float = 0.12,
) -> str | None:
    """Lee una línea en una terminal real; `None` si se cancela.

    `on_idle(texto)` se llama cuando el texto cambió y se dejó de escribir `idle_s` segundos;
    `on_enter(texto)` decide si se acepta (si no, se sigue editando).
    """
    assert termios is not None
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    new = termios.tcgetattr(fd)
    new[0] &= ~(termios.ICRNL | termios.IXON)
    new[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG | termios.IEXTEN)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    seen = editor.text
    try:
        termios.tcsetattr(fd, termios.TCSAFLUSH, new)  # Sin lo tecleado durante la espera
        sys.stdout.write("\x1b[?2004h\x1b[?25h")  # Pegado entre corchetes y cursor visible
        redraw(editor)
        while True:
            waiting = editor.text != seen or editor.waiting_escape
            if not select.select([fd], [], [], idle_s if waiting else None)[0]:
                if editor.flush_escape():
                    return None
                seen = editor.text
                on_idle(seen)
                redraw(editor)
                continue
            for action in editor.feed(decoder.decode(os.read(fd, 4096))):
                if action == "cancel":
                    return None
                if action == "tab":
                    editor.set_text(complete_path(editor.text))
                elif action == "enter" and on_enter(editor.text):
                    return editor.text
            redraw(editor)
    finally:
        sys.stdout.write("\x1b[?2004l")
        sys.stdout.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
