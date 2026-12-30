"""Contratos de datos y protocolos compartidos entre captura, tracking y render."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np


class PostureMode(str, Enum):
    """Modo de seguimiento activo según visibilidad del cuerpo en cámara."""

    NONE = "NONE"
    UPPER_BODY = "UPPER_BODY"
    FULL_BODY = "FULL_BODY"


@dataclass
class PostureState:
    """Estado de postura y métricas de cadera por frame."""

    mode: PostureMode
    lower_body_blend: float
    body_yaw_deg: float
    hip_yaw_deg: float
    hip_roll_deg: float
    torso_twist_deg: float
    hip_sway: float
    hip_center_xy: tuple[float, float]
    hips_visible: bool
    upper_confidence: float
    lower_confidence: float
    left_shoulder_elev_deg: float = 0.0
    right_shoulder_elev_deg: float = 0.0


@dataclass(frozen=True)
class MicState:
    """Lectura instantánea del lip-sync por micrófono."""

    active: bool
    rms: float
    mouth_open: float


@dataclass
class TrackingFrame:
    """Salida unificada por frame consumida por renderizado y futuro retargeting."""

    timestamp_s: float
    pose_detected: bool
    face_detected: bool
    left_hand_detected: bool
    right_hand_detected: bool
    pose_world: np.ndarray  # (33, 3) float32 suavizado
    pose_image: np.ndarray  # (33, 2) float32 normalizado [0, 1]
    pose_visibility: np.ndarray  # (33,) float32
    left_hand_world: np.ndarray  # (21, 3) float32 suavizado
    left_hand_image: np.ndarray  # (21, 2) float32 normalizado [0, 1]
    right_hand_world: np.ndarray  # (21, 3) float32 suavizado
    right_hand_image: np.ndarray  # (21, 2) float32 normalizado [0, 1]
    left_hand_openness: float
    right_hand_openness: float
    face_image: np.ndarray  # (478, 2) float32 normalizado [0, 1]
    face_blendshapes: dict[str, float]
    mic_mouth_open: float
    mouth_open_effective: float
    head_rotation_matrix: np.ndarray | None  # (3, 3) float32 o None
    head_euler_deg: np.ndarray  # (3,) float32 [pitch, yaw, roll] en grados
    gaze_xy: tuple[float, float]  # mirada horizontal/vertical en [-1, 1]
    posture: PostureState
    hand_over_face: bool = False
    hand_over_mouth: bool = False
    face_pose_confidence: float = 0.0
    image_aspect: float = 4.0 / 3.0
    face_mouth_open: float = 0.0  # Apertura vista en la cara (sin micrófono), [0, 1]


@dataclass
class CalibrationState:
    """Desplazamientos neutros capturados al calibrar al frente."""

    yaw_offset_deg: float = 0.0
    hip_offset_x: float = 0.5
    head_offset_deg: np.ndarray | None = None
    # Gestos de la cara en reposo (tecla C): se restan para que la cara seria sea la neutra.
    face_neutral: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.head_offset_deg is None:
            self.head_offset_deg = np.zeros((3,), dtype=np.float32)


@dataclass
class MouthShape:
    """Gestos de la boca además de abrirla y sonreír (todo a 0 = boca en reposo).

    "Izquierda" es la del personaje (x > 0 en el modelo), como en los ojos.
    """

    smile_tilt: float = 0.0  # [-1, 1]: + la comisura izquierda sonríe más que la derecha
    pucker: float = 0.0  # [0, 1] morritos, «O», «U»: boca estrecha y redonda
    stretch: float = 0.0  # [0, 1] boca estirada hacia los lados («E», «I»)
    frown: float = 0.0  # [0, 1] comisuras hacia abajo (tristeza, enfado)
    side: float = 0.0  # [-1, 1]: + la boca se va hacia la izquierda


@dataclass
class AvatarPose:
    """Pose esquelética y facial en espacio 3D lista para animar cualquier avatar."""

    root_translation: np.ndarray  # (3,) float32 desplazamiento mundial de la cadera
    local_rotations: dict[str, np.ndarray]  # hueso -> cuaternión local [x, y, z, w]
    mouth_open: float
    smile: float
    blink_left: float
    blink_right: float
    gaze_xy: tuple[float, float]
    left_hand_openness: float
    right_hand_openness: float
    lower_body_blend: float
    mouth_shape: MouthShape = field(default_factory=MouthShape)


@dataclass
class RunStats:
    """Resumen de rendimiento de una sesión en tiempo real."""

    frames: int
    elapsed_s: float
    avg_fps: float
    avg_track_ms: float
    peak_rss_mb: float
    final_rss_mb: float
    baseline_rss_mb: float = 0.0
    avg_render_ms: float = 0.0
    avg_vcam_ms: float = 0.0
    vcam_frames: int = 0


class FrameSource(Protocol):
    """Interfaz para fuentes de frames RGB (webcam, video o mock en pruebas)."""

    actual_width: int
    actual_height: int

    def read_rgb(self) -> tuple[np.ndarray, np.ndarray] | None: ...

    def close(self) -> None: ...


class AudioMouthSource(Protocol):
    """Interfaz para fuentes de apertura bucal por audio."""

    def read(self) -> MicState: ...

    def stop(self) -> None: ...


class TrackingPipeline(Protocol):
    """Interfaz desacoplada para backends de tracking 3D."""

    def process_rgb(
        self,
        rgb_frame: np.ndarray,
        timestamp_s: float | None = None,
        mic_mouth_open: float = 0.0,
    ) -> TrackingFrame: ...

    def close(self) -> None: ...
