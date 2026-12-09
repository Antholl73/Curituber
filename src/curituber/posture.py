"""Máquina de estados de postura (cuerpo completo vs. torso/sentado) y métricas de giro."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import numpy as np


# Índices clave de MediaPipe Pose (33 landmarks)
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

UPPER_BODY_INDICES = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
LOWER_BODY_INDICES = (LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)


class PostureMode(str, Enum):
    """Modo de seguimiento activo según visibilidad del cuerpo en cámara."""

    NONE = "NONE"
    UPPER_BODY = "UPPER_BODY"
    FULL_BODY = "FULL_BODY"


@dataclass(frozen=True)
class PostureConfig:
    """Umbrales e histéresis para cambiar entre modo sentado y cuerpo completo."""

    upper_visibility_threshold: float = 0.45
    lower_visibility_threshold: float = 0.45
    ankle_visibility_threshold: float = 0.35
    frame_margin_y: float = 0.99
    enter_full_body_frames: int = 5
    exit_full_body_frames: int = 8
    blend_speed: float = 6.0


@dataclass
class PostureState:
    """Resultado por frame del analizador de postura."""

    mode: PostureMode
    lower_body_blend: float
    body_yaw_deg: float
    upper_confidence: float
    lower_confidence: float


def _in_frame(xy: np.ndarray, margin_y: float) -> bool:
    x, y = float(xy[0]), float(xy[1])
    return -0.05 <= x <= 1.05 and 0.0 <= y <= margin_y


def estimate_torso_yaw_deg(world_landmarks: np.ndarray) -> float:
    """Estima el ángulo yaw del torso en grados [-180, 180] usando hombros y caderas 3D."""
    shoulder_vec = world_landmarks[RIGHT_SHOULDER] - world_landmarks[LEFT_SHOULDER]
    hip_vec = world_landmarks[RIGHT_HIP] - world_landmarks[LEFT_HIP]

    # Vector promedio de izquierda->derecha en el plano XZ.
    lr_x = 0.65 * float(shoulder_vec[0]) + 0.35 * float(hip_vec[0])
    lr_z = 0.65 * float(shoulder_vec[2]) + 0.35 * float(hip_vec[2])

    if abs(lr_x) < 1e-5 and abs(lr_z) < 1e-5:
        return 0.0

    # De frente a la cámara el eje LR apunta hacia -X (o +X según espejo); normalizamos
    # tomando atan2(dz, -dx) para que 0° represente estar mirando de frente.
    yaw_rad = math.atan2(lr_z, -lr_x)
    return math.degrees(yaw_rad)


class PostureAnalyzer:
    """Detecta automáticamente si el usuario está de cuerpo completo o solo torso/sentado."""

    def __init__(self, config: PostureConfig | None = None) -> None:
        self.config = config or PostureConfig()
        self._mode = PostureMode.NONE
        self._lower_blend = 0.0
        self._full_streak = 0
        self._miss_streak = 0
        self._last_t: float | None = None

    def reset(self) -> None:
        self._mode = PostureMode.NONE
        self._lower_blend = 0.0
        self._full_streak = 0
        self._miss_streak = 0
        self._last_t = None

    def update(
        self,
        pose_detected: bool,
        world_landmarks: np.ndarray | None,
        image_landmarks: np.ndarray | None,
        visibility: np.ndarray | None,
        timestamp_s: float,
    ) -> PostureState:
        dt = 0.033 if self._last_t is None else max(0.0, min(0.2, timestamp_s - self._last_t))
        self._last_t = float(timestamp_s)

        if not pose_detected or world_landmarks is None or image_landmarks is None or visibility is None:
            self._mode = PostureMode.NONE
            self._full_streak = 0
            self._miss_streak = 0
            self._lower_blend = max(0.0, self._lower_blend - self.config.blend_speed * dt)
            return PostureState(
                mode=self._mode,
                lower_body_blend=self._lower_blend,
                body_yaw_deg=0.0,
                upper_confidence=0.0,
                lower_confidence=0.0,
            )

        upper_conf = float(np.mean(visibility[list(UPPER_BODY_INDICES)]))
        knees_in_frame = (
            _in_frame(image_landmarks[LEFT_KNEE], self.config.frame_margin_y)
            and _in_frame(image_landmarks[RIGHT_KNEE], self.config.frame_margin_y)
        )
        left_ankle_ok = (
            _in_frame(image_landmarks[LEFT_ANKLE], self.config.frame_margin_y)
            and float(visibility[LEFT_ANKLE]) >= self.config.ankle_visibility_threshold
        )
        right_ankle_ok = (
            _in_frame(image_landmarks[RIGHT_ANKLE], self.config.frame_margin_y)
            and float(visibility[RIGHT_ANKLE]) >= self.config.ankle_visibility_threshold
        )

        knees_ok = (
            knees_in_frame
            and float(visibility[LEFT_KNEE]) >= self.config.lower_visibility_threshold
            and float(visibility[RIGHT_KNEE]) >= self.config.lower_visibility_threshold
        )
        # Basta con que al menos un tobillo sea visible en cuadro junto a ambas rodillas
        # para tolerar pasos laterales o cruces de piernas al bailar.
        ankles_ok = left_ankle_ok or right_ankle_ok
        full_body_visible = knees_ok and ankles_ok

        lower_vis = visibility[list(LOWER_BODY_INDICES)]
        lower_conf = float(np.mean(lower_vis)) if knees_in_frame else 0.0

        if upper_conf < self.config.upper_visibility_threshold:
            self._mode = PostureMode.NONE
            self._full_streak = 0
            self._miss_streak = 0
        elif full_body_visible:
            self._full_streak += 1
            self._miss_streak = 0
            if self._mode != PostureMode.FULL_BODY:
                if self._full_streak >= self.config.enter_full_body_frames:
                    self._mode = PostureMode.FULL_BODY
                elif self._mode == PostureMode.NONE:
                    self._mode = PostureMode.UPPER_BODY
        else:
            self._full_streak = 0
            self._miss_streak += 1
            if self._mode == PostureMode.NONE:
                self._mode = PostureMode.UPPER_BODY
            elif (
                self._mode == PostureMode.FULL_BODY
                and self._miss_streak >= self.config.exit_full_body_frames
            ):
                self._mode = PostureMode.UPPER_BODY

        target_blend = 1.0 if self._mode == PostureMode.FULL_BODY else 0.0
        step = min(1.0, self.config.blend_speed * dt)
        self._lower_blend += (target_blend - self._lower_blend) * step

        yaw_deg = estimate_torso_yaw_deg(world_landmarks)
        return PostureState(
            mode=self._mode,
            lower_body_blend=float(self._lower_blend),
            body_yaw_deg=yaw_deg,
            upper_confidence=upper_conf,
            lower_confidence=lower_conf,
        )
