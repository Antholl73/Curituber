"""Captura de cámara de baja latencia optimizada para Linux/V4L2."""

from __future__ import annotations

from dataclasses import dataclass
import sys
import cv2
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    """Configuración de captura de webcam."""

    device: int | str = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    fourcc: str = "MJPG"
    mirror: bool = True


class WebcamCapture:
    """Lector de cámara con buffer mínimo (buffersize=1) y reutilización de memoria."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cap: cv2.VideoCapture | None = None
        self._bgr_flip: np.ndarray | None = None
        self._rgb: np.ndarray | None = None
        self.actual_width: int = self.config.width
        self.actual_height: int = self.config.height
        self.actual_fps: float = float(self.config.fps)

    def open(self) -> WebcamCapture:
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.config.device, backend)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"No se pudo abrir la cámara {self.config.device}")

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.config.fourcc and len(self.config.fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.config.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        self.actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.config.width
        self.actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.config.height
        self.actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(self.config.fps)
        self._cap = cap
        return self

    def read_rgb(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Lee un frame y devuelve (bgr, rgb) reutilizando buffers internos."""
        if self._cap is None:
            raise RuntimeError("La cámara no está abierta")

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        h, w = frame.shape[:2]
        if self._rgb is None or self._rgb.shape != (h, w, 3):
            self._rgb = np.empty((h, w, 3), dtype=np.uint8)
            self._bgr_flip = np.empty((h, w, 3), dtype=np.uint8)

        if self.config.mirror:
            cv2.flip(frame, 1, dst=self._bgr_flip)
            bgr = self._bgr_flip
        else:
            bgr = frame

        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=self._rgb)
        return bgr, self._rgb

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> WebcamCapture:
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()
