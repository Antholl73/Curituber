"""Teclado de la TUI: leer teclas sueltas y no dejar que se acumulen mientras algo carga.

Lo que se teclea mientras la herramienta está ocupada (construyendo un avatar, con la ventana en
vivo abierta, descargando modelos…) se queda en la cola de la terminal. Si nadie lo tira, cada
Enter pulsado durante la espera contesta a la siguiente pregunta o elige la siguiente opción.
Por eso cada pantalla nueva empieza con la cola vacía (`keys_without_echo`) y las esperas van
dentro de `blocked_input`: ahí lo tecleado ni se ve ni cuenta. Ctrl+C sigue funcionando.
"""

from __future__ import annotations

import os
import select
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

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

_ESC_WAIT_S = 0.03  # Lo que tarda en llegar el resto de una secuencia (flechas: \x1b[A)
_MAX_SEQUENCE = 64  # Una secuencia más larga es basura: se deja de leer
_CSI_KEYS = {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT", "H": "HOME", "F": "END"}
_TILDE_KEYS = {"1": "HOME", "7": "HOME", "4": "END", "8": "END"}
_STRING_STARTS = (
    b"]",
    b"P",
    b"_",
    b"^",
    b"X",
)  # OSC, DCS, APC…: respuestas de la terminal
_WIN_KEYS = {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT", "G": "HOME", "O": "END"}


def _is_windows_console() -> bool:
    return msvcrt is not None and sys.platform == "win32"


def has_raw_keyboard() -> bool:
    """Se pueden leer teclas sueltas (termios en Linux/macOS, msvcrt en Windows)."""
    return termios is not None or _is_windows_console()


def discard_pending_keys() -> None:
    """Tira lo que se tecleó y aún no se ha leído."""
    if _is_windows_console():
        while msvcrt.kbhit():
            msvcrt.getwch()
        return
    if termios is None or not sys.stdin.isatty():
        return
    try:
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except (OSError, termios.error):
        pass


@contextmanager
def keys_without_echo() -> Iterator[None]:
    """Terminal en modo cbreak (sin eco, tecla a tecla) y empezando con la cola vacía.

    Se queda así todo el rato: cambiar de modo entre dos lecturas tiraría las teclas pulsadas
    mientras se dibujaba la pantalla.
    """
    if _is_windows_console():
        discard_pending_keys()
        yield
        return
    if termios is None or tty is None or not sys.stdin.isatty():
        yield
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSAFLUSH)  # TCSAFLUSH: tira lo tecleado antes
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


@contextmanager
def blocked_input() -> Iterator[None]:
    """Mientras algo carga, lo tecleado ni se ve ni se acumula: al terminar se tira."""
    with keys_without_echo():
        try:
            yield
        finally:
            discard_pending_keys()


def read_key(timeout: float | None = None) -> str:
    """Una tecla ya traducida (`UP`, `ENTER`, `ESC`, `a`…); "" si pasa `timeout` sin nada.

    Va dentro de `keys_without_echo`. Las teclas que el menú no usa (Supr, F1, Alt+letra…) y
    las respuestas de la terminal devuelven "" en vez de contar como Esc.
    """
    if _is_windows_console():
        return _read_key_windows(timeout)
    if termios is None:
        return "ESC"
    fd = sys.stdin.fileno()
    if not select.select([fd], [], [], timeout)[0]:
        return ""

    def more(wait: float) -> bytes:
        return os.read(fd, 1) if select.select([fd], [], [], wait)[0] else b""

    return decode_key(os.read(fd, 1), more)


def decode_key(first: bytes, more: Callable[[float], bytes]) -> str:
    """Traduce el byte `first` y los que siga; `more(espera)` da el siguiente o b"" si no hay."""
    if not first:  # Fin de la entrada
        return "ESC"
    if first in (b"\r", b"\n"):
        return "ENTER"
    if first == b"\x03":
        return "CTRL_C"
    if first in (b"\x7f", b"\x08"):
        return "BACKSPACE"
    if first == b"\x1b":
        return _decode_escape(more)
    lead = first[0]
    if lead >= 0xC0:  # Carácter UTF-8 de varios bytes (ñ, á…)
        extra = 1 if lead < 0xE0 else 2 if lead < 0xF0 else 3
        first += b"".join(more(_ESC_WAIT_S) for _ in range(extra))
    return first.decode("utf-8", errors="ignore")


def _decode_escape(more: Callable[[float], bytes]) -> str:
    """Esc suelto, flecha o Inicio/Fin; cualquier otra secuencia se lee entera y se ignora."""
    nxt = more(_ESC_WAIT_S)
    if not nxt or nxt == b"\x1b":
        return "ESC"
    if nxt == b"O":  # SS3: flechas en modo aplicación
        code = more(_ESC_WAIT_S).decode("latin-1")
        return _CSI_KEYS.get(code, "")
    if nxt == b"[":
        body = ""
        while len(body) < _MAX_SEQUENCE:
            ch = more(_ESC_WAIT_S)
            if not ch:
                return ""
            body += ch.decode("latin-1")
            if "@" <= body[-1] <= "~":  # Byte final de la secuencia
                break
        params, final = body[:-1], body[-1:]
        if final == "~":
            return _TILDE_KEYS.get(params.split(";")[0], "")
        return "" if params.startswith("?") else _CSI_KEYS.get(final, "")
    if nxt in _STRING_STARTS:  # Termina en BEL o en ESC \
        prev = b""
        for _ in range(4096):
            ch = more(_ESC_WAIT_S)
            if not ch or ch == b"\x07" or (prev == b"\x1b" and ch == b"\\"):
                break
            prev = ch
    return ""  # Alt+tecla u otra secuencia que el menú no usa


def _read_key_windows(timeout: float | None = None) -> str:
    """Lee teclas y flechas en la consola de Windows con `msvcrt` ("" si pasa `timeout`)."""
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
        return _WIN_KEYS.get(msvcrt.getwch(), "")
    return ch
