"""Contexto OpenGL sin ventana en la gráfica que mueve la pantalla (en portátiles, la integrada).

En un portátil con dos gráficas, EGL ofrece primero la dedicada (NVIDIA). Para dibujar un avatar no
hace falta: despertarla gasta batería y calienta. La gráfica principal (`boot_vga` en sysfs) es la
que ya está encendida moviendo el escritorio, así que se usa esa; en un PC con una sola gráfica es
la misma de siempre.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import moderngl

_EGL_EXTENSIONS = 0x3055
_EGL_DRM_DEVICE_FILE_EXT = 0x3233
_MAX_DEVICES = 16


def pick_primary_device(
    drm_nodes: list[str | None],
    *,
    sys_drm_dir: Path = Path("/sys/class/drm"),
) -> int | None:
    """Índice del primer dispositivo cuyo nodo DRM (`/dev/dri/cardN`) es la gráfica principal.

    `drm_nodes` va en el orden de EGL (`None` para dispositivos sin nodo, como el render por
    software). Devuelve `None` si ninguno está marcado como principal en sysfs.
    """
    for index, node in enumerate(drm_nodes):
        if not node:
            continue
        flag = sys_drm_dir / Path(node).name / "device" / "boot_vga"
        try:
            if flag.read_text(encoding="ascii").strip() == "1":
                return index
        except OSError:
            continue
    return None


def _egl_drm_nodes() -> list[str | None]:
    """Nodo DRM de cada dispositivo EGL, en el mismo orden que usa `glcontext` (vacía si falla)."""
    lib_name = ctypes.util.find_library("EGL")
    if lib_name is None:
        return []
    try:
        egl = ctypes.CDLL(lib_name)
        egl.eglGetProcAddress.restype = ctypes.c_void_p
        egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
        query_devices_ptr = egl.eglGetProcAddress(b"eglQueryDevicesEXT")
        query_string_ptr = egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    except (OSError, AttributeError):
        return []
    if not query_devices_ptr or not query_string_ptr:
        return []
    query_devices = ctypes.CFUNCTYPE(
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
    )(query_devices_ptr)
    query_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
        query_string_ptr
    )
    devices = (ctypes.c_void_p * _MAX_DEVICES)()
    count = ctypes.c_int(0)
    if not query_devices(_MAX_DEVICES, devices, ctypes.byref(count)):
        return []
    nodes: list[str | None] = []
    for i in range(count.value):
        extensions = query_string(devices[i], _EGL_EXTENSIONS) or b""
        node = None
        if b"EGL_EXT_device_drm" in extensions:
            raw = query_string(devices[i], _EGL_DRM_DEVICE_FILE_EXT)
            node = raw.decode(errors="ignore") if raw else None
        nodes.append(node)
    return nodes


def primary_egl_device_index() -> int | None:
    """Índice EGL de la gráfica principal en Linux, o `None` si no se puede saber."""
    if not sys.platform.startswith("linux"):
        return None
    return pick_primary_device(_egl_drm_nodes())


def create_headless_context() -> moderngl.Context:
    """Contexto OpenGL sin ventana: EGL en la gráfica principal (Linux) o el de serie."""
    import moderngl

    if sys.platform.startswith("linux"):
        # EGL funciona sin servidor gráfico; si el driver no lo ofrece, se usa el backend normal.
        index = primary_egl_device_index()
        if index is not None:
            with contextlib.suppress(Exception):
                return moderngl.create_standalone_context(backend="egl", device_index=index)
        with contextlib.suppress(Exception):
            return moderngl.create_standalone_context(backend="egl")
    return moderngl.create_standalone_context()
