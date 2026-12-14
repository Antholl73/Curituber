"""Qué sabe dibujar la terminal: imágenes kitty o sixel, color verdadero, 256 colores o nada.

Se pregunta a la propia terminal (consulta de imagen kitty + atributos del dispositivo, DA1) y,
si no contesta, se deduce de las variables de entorno. `CURITUBER_PREVIEW` fuerza un modo:
`kitty`, `sixel`, `truecolor`, `256`, `ascii` u `off`.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import select
import shutil
import sys

try:
    import fcntl
    import termios
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]

PREVIEW_MODES = ("kitty", "sixel", "truecolor", "256", "ascii", "off")
_KITTY_QUERY = "\x1b_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\"
_DA1_QUERY = "\x1b[c"


@dataclass(frozen=True)
class TermInfo:
    """Tamaño de la terminal en celdas y en píxeles por celda (0 si no se sabe)."""

    cols: int
    rows: int
    cell_w: int = 0
    cell_h: int = 0

    @property
    def cell_aspect(self) -> float:
        """Alto/ancho de una celda; 2.0 si la terminal no da sus píxeles."""
        if self.cell_w > 0 and self.cell_h > 0:
            return self.cell_h / self.cell_w
        return 2.0


def terminal_info() -> TermInfo:
    """Columnas, filas y píxeles por celda (TIOCGWINSZ si existe)."""
    size = shutil.get_terminal_size((84, 24))
    cell_w = cell_h = 0
    if fcntl is not None and termios is not None and sys.stdout.isatty():
        try:
            import struct

            packed = fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\0" * 8)
            rows, cols, px_w, px_h = struct.unpack("HHHH", packed)
            if rows and cols and px_w and px_h:
                cell_w, cell_h = px_w // cols, px_h // rows
        except OSError:
            pass
    return TermInfo(size.columns, size.lines, cell_w, cell_h)


def _query_terminal(timeout: float = 0.3) -> str:
    """Manda la consulta kitty + DA1 y lee la respuesta hasta el final de DA1 (`c`)."""
    if termios is None or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return ""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    new = termios.tcgetattr(fd)
    new[3] &= ~(termios.ICANON | termios.ECHO)
    reply = b""
    try:
        # TCSAFLUSH: lo tecleado antes no se mezcla con la respuesta.
        termios.tcsetattr(fd, termios.TCSAFLUSH, new)
        sys.stdout.write(_KITTY_QUERY + _DA1_QUERY)
        sys.stdout.flush()
        while select.select([fd], [], [], timeout)[0]:
            reply += os.read(fd, 256)
            if reply.rstrip().endswith(b"c") and b"\x1b[?" in reply:
                break
    except OSError:
        return ""
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)
    return reply.decode("latin-1", errors="ignore")


def mode_from_reply(reply: str, env: dict[str, str]) -> str | None:
    """Modo de imagen según la respuesta de la terminal (`None` si no hay protocolo gráfico)."""
    if "\x1b_Gi=31;OK" in reply:
        return "kitty"
    start = reply.find("\x1b[?")
    if start >= 0:
        params = reply[start + 3 :].split("c", 1)[0].split(";")
        if "4" in params:
            return "sixel"
    if not reply and (env.get("TERM") == "xterm-kitty" or env.get("KITTY_WINDOW_ID")):
        return "kitty"
    return None


def color_mode(env: dict[str, str], *, use_color: bool) -> str:
    """`truecolor`, `256` o `ascii` según lo que anuncie la terminal."""
    term = env.get("TERM", "")
    if not use_color or "NO_COLOR" in env or term == "dumb":
        return "ascii"
    if env.get("COLORTERM", "").lower() in ("truecolor", "24bit") or "direct" in term:
        return "truecolor"
    if env.get("WT_SESSION") or env.get("TERM_PROGRAM") in ("vscode", "iTerm.app", "WezTerm"):
        return "truecolor"
    return "256"


_cached_mode: str | None = None


def detect_preview_mode(*, use_color: bool) -> str:
    """Mejor forma de dibujar la vista previa en esta terminal (se pregunta una sola vez)."""
    global _cached_mode
    forced = os.environ.get("CURITUBER_PREVIEW", "").strip().lower()
    if forced in PREVIEW_MODES:
        return forced
    if _cached_mode is not None:
        return _cached_mode
    env = dict(os.environ)
    mode = color_mode(env, use_color=use_color)
    # En tmux/screen las imágenes no pasan sin configuración extra, y la consola Linux pura
    # escribiría la consulta como texto: en esos casos, bloques de color sin preguntar.
    asks = not env.get("TMUX") and not env.get("STY") and env.get("TERM") != "linux"
    if mode != "ascii" and asks:
        mode = mode_from_reply(_query_terminal(), env) or mode
    _cached_mode = mode
    return mode
