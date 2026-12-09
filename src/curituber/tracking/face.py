"""Submódulo de seguimiento facial (478 landmarks, 51 blendshapes, mirada y cabeza 3D)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from scipy.spatial.transform import Rotation

from curituber.core.filters import VectorOneEuroFilter
from curituber.core.topology import BLENDSHAPE_INDEX, BLENDSHAPE_KEYS, FACE_LANDMARK_COUNT


def rotation_matrix_to_euler_deg(rot: np.ndarray) -> np.ndarray:
    """Convierte una matriz 3x3 de rotación facial a ángulos [pitch, yaw, roll] en grados."""
    u, _, vt = np.linalg.svd(np.asarray(rot[:3, :3], dtype=np.float64))
    ortho = u @ vt
    if np.linalg.det(ortho) < 0.0:
        u[:, -1] *= -1.0
        ortho = u @ vt
    euler = Rotation.from_matrix(ortho).as_euler("xyz", degrees=True)
    return euler.astype(np.float32)


def estimate_gaze_xy(blendshapes: dict[str, float]) -> tuple[float, float]:
    """Calcula vector de mirada (x: der/izq, y: arriba/abajo) en [-1, 1]."""
    left_x = blendshapes.get("eyeLookOutLeft", 0.0) - blendshapes.get("eyeLookInLeft", 0.0)
    right_x = blendshapes.get("eyeLookInRight", 0.0) - blendshapes.get("eyeLookOutRight", 0.0)
    gx = 0.5 * (left_x + right_x)

    up = 0.5 * (blendshapes.get("eyeLookUpLeft", 0.0) + blendshapes.get("eyeLookUpRight", 0.0))
    down = 0.5 * (blendshapes.get("eyeLookDownLeft", 0.0) + blendshapes.get("eyeLookDownRight", 0.0))
    gy = up - down
    return (
        float(np.clip(gx, -1.0, 1.0)),
        float(np.clip(gy, -1.0, 1.0)),
    )


def _extract_blendshape_vector(
    result: mp_vision.FaceLandmarkerResult,
    out: np.ndarray,
) -> bool:
    if not result.face_blendshapes:
        out.fill(0.0)
        return False

    out.fill(0.0)
    for cat in result.face_blendshapes[0]:
        idx = BLENDSHAPE_INDEX.get(cat.category_name)
        if idx is not None:
            out[idx] = float(cat.score)
    return True


@dataclass
class FaceOutput:
    """Resultado facial suavizado por frame."""

    detected: bool
    face_image: np.ndarray
    blendshapes: dict[str, float]
    head_rotation_matrix: np.ndarray | None
    head_euler_deg: np.ndarray
    gaze_xy: tuple[float, float]


class FaceTracker:
    """Envuelve MediaPipe FaceLandmarker con suavizado One Euro y orientación de cabeza."""

    def __init__(self, model_path: Path) -> None:
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._detector = mp_vision.FaceLandmarker.create_from_options(opts)
        self._blend_filter = VectorOneEuroFilter((len(BLENDSHAPE_KEYS),), min_cutoff=2.4, beta=0.06)
        self._image_filter = VectorOneEuroFilter(
            (FACE_LANDMARK_COUNT, 2), min_cutoff=2.4, beta=0.35
        )
        self._euler_filter = VectorOneEuroFilter((3,), min_cutoff=1.8, beta=0.06)

        self._raw_blend = np.zeros((len(BLENDSHAPE_KEYS),), dtype=np.float32)
        self._raw_image = np.zeros((FACE_LANDMARK_COUNT, 2), dtype=np.float32)
        self._raw_euler = np.zeros((3,), dtype=np.float32)

    def empty_output(self) -> FaceOutput:
        self._blend_filter.reset()
        self._image_filter.reset()
        self._euler_filter.reset()
        self._raw_blend.fill(0.0)
        return FaceOutput(
            detected=False,
            face_image=self._raw_image,
            blendshapes={key: 0.0 for key in BLENDSHAPE_KEYS},
            head_rotation_matrix=None,
            head_euler_deg=self._raw_euler,
            gaze_xy=(0.0, 0.0),
        )

    def detect(self, mp_image: mp.Image, ts_ms: int, ts_s: float) -> FaceOutput:
        res = self._detector.detect_for_video(mp_image, ts_ms)
        has_lms = bool(res.face_landmarks)
        has_blend = _extract_blendshape_vector(res, self._raw_blend)
        if not (has_lms or has_blend):
            return self.empty_output()

        smooth_blend = self._blend_filter(self._raw_blend, ts_s)

        if has_lms:
            flms = res.face_landmarks[0]
            limit = min(FACE_LANDMARK_COUNT, len(flms))
            for j in range(limit):
                self._raw_image[j, 0] = flms[j].x
                self._raw_image[j, 1] = flms[j].y
            smooth_image = self._image_filter(self._raw_image, ts_s)
        else:
            self._image_filter.reset()
            smooth_image = self._raw_image

        head_rot: np.ndarray | None = None
        if res.facial_transformation_matrixes:
            mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float32)
            head_rot = mat[:3, :3].copy()
            np.copyto(self._raw_euler, rotation_matrix_to_euler_deg(head_rot))
            smooth_euler = self._euler_filter(self._raw_euler, ts_s)
        else:
            self._euler_filter.reset()
            smooth_euler = self._raw_euler

        blend_dict = {
            key: float(np.clip(smooth_blend[idx], 0.0, 1.0))
            for idx, key in enumerate(BLENDSHAPE_KEYS)
        }
        return FaceOutput(
            detected=True,
            face_image=smooth_image,
            blendshapes=blend_dict,
            head_rotation_matrix=head_rot,
            head_euler_deg=smooth_euler,
            gaze_xy=estimate_gaze_xy(blend_dict),
        )

    def close(self) -> None:
        self._detector.close()
