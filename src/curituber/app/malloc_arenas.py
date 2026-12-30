"""Menos RAM en Linux: limita las «arenas» de memoria de glibc del proceso de Curituber.

glibc da a cada hilo que pide memoria su propia reserva (arena), hasta 8 por núcleo. MediaPipe, el
seguimiento en paralelo, la cámara y el micrófono usan varios hilos, y cada arena se queda con la
memoria que ya se liberó. Con 2 arenas el modo en vivo ocupa unos 25-30 MB menos con los mismos
FPS (medido: 46,6 FPS en ambos casos). Solo cambia dónde se guarda la memoria, no lo que se
calcula: el avatar y el seguimiento dan exactamente lo mismo.

Hay que llamarlo al arrancar, antes de importar NumPy, OpenCV o MediaPipe: glibc fija el límite
cuando ya existen 9 arenas y después no lo cambia. Solo afecta a este proceso; los subprocesos
de importar y de video siguen con el reparto normal.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys

MAX_ARENAS = 2
_M_ARENA_MAX = -8  # Parámetro de `mallopt` en glibc (malloc.h)


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None)  # Las funciones ya cargadas en el proceso, entre ellas `mallopt`


def limit_malloc_arenas(max_arenas: int = MAX_ARENAS) -> bool:
    """Limita las arenas de malloc a `max_arenas`; True si se aplicó.

    No hace nada fuera de Linux ni si ya se fijó `MALLOC_ARENA_MAX` (glibc lo aplicó al arrancar
    y manda lo que se haya elegido a mano).
    """
    if not sys.platform.startswith("linux") or "MALLOC_ARENA_MAX" in os.environ:
        return False
    with contextlib.suppress(OSError, AttributeError):
        return bool(_libc().mallopt(_M_ARENA_MAX, int(max_arenas)))
    return False
