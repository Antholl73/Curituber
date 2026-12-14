"""Caché de la vuelta del avatar para el menú: una tira PNG por avatar en `cache/turntable/`.

El render se hace en un subproceso (`_spin_worker`) para que el menú no espere y para que un fallo
del driver de OpenGL no lo tumbe. La clave depende del archivo (ruta, tamaño y fecha) y de cómo se
renderiza (`SPIN_VERSION`, fotogramas y alto): si cambia algo, se vuelve a renderizar.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from curituber.assets.mannequin import get_cache_dir

SPIN_VERSION = 1  # Subir al cambiar la pose, la cámara o la luz de la vuelta
SPIN_FRAMES = 36
SPIN_HEIGHT = 360  # Alto en píxeles de cada fotograma guardado
SPIN_TIMEOUT_S = 90.0


def spin_cache_path(
    glb: Path,
    cache_dir: Path | None = None,
    *,
    frames: int = SPIN_FRAMES,
    height: int = SPIN_HEIGHT,
) -> Path:
    """Dónde va la tira de fotogramas de `glb` (cambia si el archivo cambia)."""
    st = glb.stat()
    raw = f"{glb.resolve()}|{st.st_size}|{st.st_mtime_ns}|v{SPIN_VERSION}|{frames}|{height}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return get_cache_dir(cache_dir) / "turntable" / f"{glb.stem}_{digest}.png"


def save_strip(frames: list[np.ndarray], path: Path) -> None:
    """Guarda los fotogramas uno al lado de otro en un PNG (escritura atómica).

    Borra las tiras viejas del mismo avatar: solo cuenta la última versión del archivo.
    """
    from PIL import Image

    sizes = {f.shape for f in frames}
    if not frames or len(sizes) != 1:
        raise ValueError("Los fotogramas de la vuelta deben existir y medir lo mismo")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    Image.fromarray(np.concatenate(frames, axis=1), "RGBA").save(tmp, format="PNG")
    os.replace(tmp, path)
    stem = path.stem.rsplit("_", 1)[0]
    for old in path.parent.glob("*.png"):
        if old != path and old.stem.rsplit("_", 1)[0] == stem:
            old.unlink(missing_ok=True)


def load_strip(path: Path, frames: int = SPIN_FRAMES) -> list[np.ndarray]:
    """Lee una tira guardada con `save_strip` y la parte en `frames` fotogramas."""
    from PIL import Image

    with Image.open(path) as img:
        strip = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    width = strip.shape[1] // frames
    if width <= 0 or width * frames != strip.shape[1]:
        raise ValueError(f"La tira {path.name} no tiene {frames} fotogramas")
    return [strip[:, i * width : (i + 1) * width].copy() for i in range(frames)]


class SpinJob:
    """Fotogramas de la vuelta de un avatar: de la caché o renderizados en segundo plano."""

    def __init__(self, glb: Path, cache_dir: Path | None = None) -> None:
        self.glb = glb
        self.path = spin_cache_path(glb, cache_dir)
        self.failed = False
        self._frames: list[np.ndarray] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._started = 0.0
        if not self.path.is_file():
            self._start()

    def _start(self) -> None:
        cmd = [sys.executable, "-m", "curituber.app._spin_worker", str(self.glb)]
        cmd += ["--out", str(self.path), "--frames", str(SPIN_FRAMES)]
        cmd += ["--height", str(SPIN_HEIGHT)]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._started = time.monotonic()
        except OSError:
            self.failed = True

    @property
    def pending(self) -> bool:
        """Todavía se está renderizando (ni listo ni fallido)."""
        return self._frames is None and not self.failed

    def frames(self) -> list[np.ndarray] | None:
        """Los fotogramas si ya están; `None` mientras se renderizan o si falló."""
        if self._frames is not None or self.failed:
            return self._frames
        if self._proc is not None:
            code = self._proc.poll()
            if code is None:
                if time.monotonic() - self._started > SPIN_TIMEOUT_S:
                    self.close()
                    self.failed = True
                return None
            self._proc = None
            if code != 0:
                self.failed = True
                return None
        try:
            self._frames = load_strip(self.path)
        except (OSError, ValueError):  # Tira rota o a medias: no hay miniatura
            self.failed = True
        return self._frames

    def close(self) -> None:
        """Para el subproceso si sigue en marcha (al salir del menú)."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()
        self._proc = None
