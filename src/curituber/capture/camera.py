"""Captura de cámara de baja latencia multiplataforma (Linux V4L2, Windows DirectShow/MSMF, macOS AVFoundation)."""

from __future__ import annotations

from dataclasses import dataclass
import os
import struct
import sys
import threading
import cv2
import numpy as np

try:
    import fcntl
except ImportError:  # Windows no tiene fcntl
    fcntl = None  # type: ignore[assignment]


_VIDIOC_S_CTRL = 0xC008561C
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903


def _disable_v4l2_dynamic_framerate(device: int | str) -> None:
    """Desactiva la caída de FPS en baja luz del controlador UVC/V4L2 (solo Linux)."""
    if not sys.platform.startswith("linux") or fcntl is None:
        return
    dev_path = f"/dev/video{device}" if isinstance(device, int) else str(device)
    if not dev_path.startswith("/dev/video"):
        return
    try:
        fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return
    try:
        ctrl = bytearray(struct.pack("Ii", _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0))
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, ctrl)
    except OSError:
        pass
    finally:
        os.close(fd)


def _camera_backends_for_platform(platform: str | None = None) -> tuple[int, ...]:
    """Orden de backends OpenCV de menor latencia según el sistema operativo."""
    plat = platform or sys.platform
    if plat.startswith("linux"):
        return (cv2.CAP_V4L2, cv2.CAP_ANY)
    if plat == "win32":
        backends: list[int] = []
        for name in ("CAP_DSHOW", "CAP_MSMF"):
            val = getattr(cv2, name, None)
            if isinstance(val, int):
                backends.append(val)
        backends.append(cv2.CAP_ANY)
        return tuple(backends)
    if plat == "darwin":
        avf = getattr(cv2, "CAP_AVFOUNDATION", None)
        return (avf, cv2.CAP_ANY) if isinstance(avf, int) else (cv2.CAP_ANY,)
    return (cv2.CAP_ANY,)


def _decode_bgr_rgb(
    frame: np.ndarray,
    mirror: bool,
    bgr_buf: np.ndarray | None,
    rgb_buf: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voltea opcionalmente y convierte BGR->RGB reutilizando buffers pre-asignados."""
    h, w = frame.shape[:2]
    if rgb_buf is None or rgb_buf.shape != (h, w, 3):
        rgb_buf = np.empty((h, w, 3), dtype=np.uint8)
    if bgr_buf is None or bgr_buf.shape != (h, w, 3):
        bgr_buf = np.empty((h, w, 3), dtype=np.uint8)

    if mirror:
        cv2.flip(frame, 1, dst=bgr_buf)
        bgr = bgr_buf
    else:
        np.copyto(bgr_buf, frame)
        bgr = bgr_buf

    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=rgb_buf)
    return bgr, bgr_buf, rgb_buf


@dataclass(frozen=True)
class CameraConfig:
    """Configuración de captura de webcam."""

    device: int | str = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    fourcc: str = "MJPG"
    mirror: bool = True
    lock_framerate: bool = True
    async_capture: bool = True


class WebcamCapture:
    """Lector de cámara con buffer mínimo, bloqueo de FPS reales y lectura asíncrona."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cap: cv2.VideoCapture | None = None
        self._bgr_flip: np.ndarray | None = None
        self._rgb: np.ndarray | None = None
        self.actual_width: int = self.config.width
        self.actual_height: int = self.config.height
        self.actual_fps: float = float(self.config.fps)

        # Estado del hilo productor para captura sin bloqueo en el hilo de tracking.
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._shared_bgr: np.ndarray | None = None
        self._shared_rgb: np.ndarray | None = None
        self._out_bgr: np.ndarray | None = None
        self._out_rgb: np.ndarray | None = None
        self._frame_seq: int = 0
        self._last_read_seq: int = 0
        self._eof: bool = False

    def open(self) -> WebcamCapture:
        cap: cv2.VideoCapture | None = None
        for backend in _camera_backends_for_platform():
            candidate = cv2.VideoCapture(self.config.device, backend)
            if candidate.isOpened():
                cap = candidate
                break
            candidate.release()
        if cap is None:
            raise RuntimeError(f"No se pudo abrir la cámara {self.config.device}")

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2 if self.config.async_capture else 1)
        if self.config.fourcc and len(self.config.fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.config.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        if self.config.lock_framerate:
            _disable_v4l2_dynamic_framerate(self.config.device)

        self.actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.config.width
        self.actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.config.height
        self.actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(self.config.fps)
        self._cap = cap
        self._stop_event.clear()
        self._eof = False
        self._frame_seq = 0
        self._last_read_seq = 0

        if self.config.async_capture:
            self._reader_thread = threading.Thread(
                target=self._capture_loop, name="curituber-cam", daemon=True
            )
            self._reader_thread.start()
        return self

    def _capture_loop(self) -> None:
        prod_flip: np.ndarray | None = None
        prod_rgb: np.ndarray | None = None
        cap = self._cap
        if cap is None:
            return

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                break

            bgr, prod_flip, prod_rgb = _decode_bgr_rgb(
                frame, self.config.mirror, prod_flip, prod_rgb
            )
            with self._cond:
                if self._shared_bgr is None or self._shared_bgr.shape != bgr.shape:
                    self._shared_bgr = np.empty_like(bgr)
                    self._shared_rgb = np.empty_like(prod_rgb)
                np.copyto(self._shared_bgr, bgr)
                assert self._shared_rgb is not None
                np.copyto(self._shared_rgb, prod_rgb)
                self._frame_seq += 1
                self._cond.notify_all()

    def read_rgb(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Lee el frame más reciente y devuelve (bgr, rgb) reutilizando buffers internos."""
        if self._cap is None:
            raise RuntimeError("La cámara no está abierta")

        if self.config.async_capture:
            with self._cond:
                while (
                    self._frame_seq == self._last_read_seq
                    and not self._stop_event.is_set()
                    and not self._eof
                ):
                    if not self._cond.wait(timeout=0.5):
                        break
                if (
                    self._frame_seq == self._last_read_seq
                    or self._shared_bgr is None
                    or self._shared_rgb is None
                ):
                    return None
                if self._out_bgr is None or self._out_bgr.shape != self._shared_bgr.shape:
                    self._out_bgr = np.empty_like(self._shared_bgr)
                    self._out_rgb = np.empty_like(self._shared_rgb)
                np.copyto(self._out_bgr, self._shared_bgr)
                assert self._out_rgb is not None
                np.copyto(self._out_rgb, self._shared_rgb)
                self._last_read_seq = self._frame_seq
                return self._out_bgr, self._out_rgb

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        bgr, self._bgr_flip, self._rgb = _decode_bgr_rgb(
            frame, self.config.mirror, self._bgr_flip, self._rgb
        )
        return bgr, self._rgb

    def close(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=1.0)
            self._reader_thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> WebcamCapture:
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()
