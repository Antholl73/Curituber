"""Salida de avatar 3D a cámara virtual (v4l2loopback / pyvirtualcam) con buffers reutilizables."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import sys
from typing import TYPE_CHECKING, Protocol, Self

import numpy as np

from curituber.output.v4l2 import (
    V4L2_MODPROBE_CMD,
    detect_v4l2loopback,
    kernel_modules_missing,
    kernel_reboot_hint,
)

if TYPE_CHECKING:
    import moderngl

VCAM_BG_COLORS: dict[str, tuple[float, float, float, float]] = {
    "green": (0.0, 0.85, 0.15, 1.0),
    "blue": (0.0, 0.25, 0.90, 1.0),
    "dark": (0.07, 0.08, 0.11, 1.0),
}
VCAM_BG_ORDER: tuple[str, ...] = ("green", "dark", "blue")


class _CameraHandle(Protocol):
    """Lo que se usa de `pyvirtualcam.Camera` (permite simularla en pruebas)."""

    @property
    def device(self) -> str: ...
    def send(self, frame: np.ndarray) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class VirtualCamConfig:
    """Configuración de salida hacia cámara virtual."""

    width: int = 960
    height: int = 720
    fps: int = 30
    device: str | None = None
    bg_mode: str = "green"


class OffscreenFrameReader:
    """FBO offscreen y buffers NumPy pre-asignados (0 asignaciones por frame) para salida RGB."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int) -> None:
        self.width = max(16, int(width))
        self.height = max(16, int(height))
        self._ctx = ctx
        self.fbo = ctx.simple_framebuffer((self.width, self.height), components=4)
        # Buffer crudo OpenGL (origen abajo-izquierda) + buffer RGB volteado para cámara virtual.
        self._raw_buf = bytearray(self.width * self.height * 3)
        self._raw_view = np.frombuffer(self._raw_buf, dtype=np.uint8).reshape(
            (self.height, self.width, 3)
        )
        self._rgb_out = np.empty((self.height, self.width, 3), dtype=np.uint8)

    def begin(self, clear_rgba: tuple[float, float, float, float]) -> None:
        """Activa el FBO y lo limpia con el color de fondo de la cámara virtual."""
        self.fbo.use()
        self._ctx.viewport = (0, 0, self.width, self.height)
        self._ctx.clear(*clear_rgba)

    def read_rgb(self) -> np.ndarray:
        """Lee el FBO al buffer pre-asignado y devuelve la vista RGB orientada arriba->abajo."""
        self.fbo.read_into(self._raw_buf, components=3, alignment=1)
        np.copyto(self._rgb_out, self._raw_view[::-1])
        return self._rgb_out

    def read_rgb_top_down(self) -> np.ndarray:
        """Lee un FBO que ya tiene las filas de arriba abajo (sin la copia del volteo)."""
        self.fbo.read_into(self._rgb_out, components=3, alignment=1)
        return self._rgb_out

    def release(self) -> None:
        """Libera el FBO de la GPU."""
        self.fbo.release()


class VirtualCamSink:
    """Envía frames RGB pre-asignados a una cámara virtual V4L2 (`pyvirtualcam`)."""

    def __init__(
        self,
        config: VirtualCamConfig | None = None,
        *,
        camera_factory: Callable[..., _CameraHandle] | None = None,
    ) -> None:
        cfg = config or VirtualCamConfig()
        if cfg.bg_mode not in VCAM_BG_COLORS:
            raise ValueError(f"Fondo de cámara virtual inválido: {cfg.bg_mode}")
        self.config = cfg
        self._camera_factory = camera_factory
        self._cam: _CameraHandle | None = None
        self.device_name: str = cfg.device or ""
        self.frames_sent: int = 0

    def open(self) -> str:
        """Abre la cámara virtual: v4l2loopback en Linux, OBS Virtual Camera en Windows/macOS."""
        is_linux = sys.platform.startswith("linux")
        target_dev = self.config.device
        if target_dev is None and is_linux:
            status = detect_v4l2loopback()
            if status.recommended_device is None:
                if kernel_modules_missing():
                    raise RuntimeError(
                        "No se encontró ninguna cámara virtual v4l2loopback activa.\n"
                        + kernel_reboot_hint()
                    )
                raise RuntimeError(
                    "No se encontró ninguna cámara virtual v4l2loopback activa.\n"
                    f"Ejecuta primero:\n  {V4L2_MODPROBE_CMD}"
                )
            target_dev = status.recommended_device

        factory = self._camera_factory
        if factory is None:
            import pyvirtualcam

            def _default_factory(**kwargs: object) -> _CameraHandle:
                return pyvirtualcam.Camera(fmt=pyvirtualcam.PixelFormat.RGB, **kwargs)  # type: ignore[arg-type]

            factory = _default_factory

        cam_kwargs: dict[str, object] = {
            "width": self.config.width,
            "height": self.config.height,
            "fps": self.config.fps,
        }
        if target_dev is not None:
            cam_kwargs["device"] = target_dev

        try:
            self._cam = factory(**cam_kwargs)
        except Exception as exc:
            if is_linux:
                hint = f"Verifica que v4l2loopback esté cargado con:\n  {V4L2_MODPROBE_CMD}"
            else:
                hint = "Instala OBS Studio (incluye OBS Virtual Camera) y vuelve a intentarlo."
            raise RuntimeError(
                f"No se pudo abrir la cámara virtual ({target_dev or 'auto'}): {exc}\n{hint}"
            ) from exc

        self.device_name = str(getattr(self._cam, "device", target_dev or "Virtual Camera"))
        self.frames_sent = 0
        return self.device_name

    def send_rgb(self, rgb: np.ndarray) -> None:
        """Envía un frame RGB `(alto, ancho, 3)` uint8 a la cámara virtual."""
        if self._cam is None:
            raise RuntimeError("VirtualCamSink no está abierto (llama a open() primero).")
        self._cam.send(rgb)
        self.frames_sent += 1

    def close(self) -> None:
        """Cierra la cámara virtual (se puede llamar varias veces)."""
        if self._cam is not None:
            self._cam.close()
            self._cam = None

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
