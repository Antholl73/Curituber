"""Submódulo de seguimiento facial (478 landmarks, 51 blendshapes, Hold & Decay y auto-parpadeo)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from scipy.spatial.transform import Rotation

from curituber.core.filters import VectorOneEuroFilter
from curituber.core.topology import BLENDSHAPE_INDEX, BLENDSHAPE_KEYS, FACE_LANDMARK_COUNT
from curituber.tracking.blink import NaturalBlink
from curituber.tracking.mouth import lip_gap_ratio
from curituber.tracking.occlusion import OcclusionState

# Los gestos van en un vector con un hueco más al final: la separación de los labios
# (`lip_gap_ratio`), que así pasa por el mismo suavizado, Hold & Decay y freno por oclusión.
_N_BLEND = len(BLENDSHAPE_KEYS)
_GAP_I = _N_BLEND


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
    down = 0.5 * (
        blendshapes.get("eyeLookDownLeft", 0.0) + blendshapes.get("eyeLookDownRight", 0.0)
    )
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
class RawFaceInference:
    """Lectura cruda antes de aplicar estabilización por oclusión."""

    detected: bool
    has_landmarks: bool
    has_blendshapes: bool
    raw_image: np.ndarray
    head_rot: np.ndarray | None
    raw_euler: np.ndarray | None


@dataclass
class FaceOutput:
    """Resultado facial suavizado por frame."""

    detected: bool
    face_image: np.ndarray
    blendshapes: dict[str, float]
    head_rotation_matrix: np.ndarray | None
    head_euler_deg: np.ndarray
    gaze_xy: tuple[float, float]
    pose_confidence: float = 0.0
    lips_gap: float = 0.0  # Separación interior de los labios / ancho de la boca


class FaceTracker:
    """Envuelve MediaPipe FaceLandmarker con Hold & Decay ante oclusiones y auto-parpadeo."""

    HOLD_WINDOW_S = 0.40
    DECAY_END_S = 1.40

    def __init__(self, model_path: Path) -> None:
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.40,
            min_tracking_confidence=0.35,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._detector = mp_vision.FaceLandmarker.create_from_options(opts)
        self._blend_filter = VectorOneEuroFilter((_N_BLEND + 1,), min_cutoff=2.4, beta=0.06)
        self._image_filter = VectorOneEuroFilter(
            (FACE_LANDMARK_COUNT, 2), min_cutoff=2.4, beta=0.35
        )
        self._euler_filter = VectorOneEuroFilter((3,), min_cutoff=1.8, beta=0.06)

        self._raw_blend = np.zeros((_N_BLEND + 1,), dtype=np.float32)
        self._raw_image = np.zeros((FACE_LANDMARK_COUNT, 2), dtype=np.float32)
        self._raw_xyz = np.zeros((FACE_LANDMARK_COUNT, 3), dtype=np.float32)  # En píxeles
        self._raw_euler = np.zeros((3,), dtype=np.float32)

        # Estado de memoria temporal para Hold & Decay
        self._has_valid = False
        self._last_valid_ts: float = -1e9
        self._last_step_ts: float | None = None
        self._held_blend = np.zeros((_N_BLEND + 1,), dtype=np.float32)
        self._held_euler = np.zeros((3,), dtype=np.float32)
        self._held_rot: np.ndarray | None = None
        self._auto_blink = NaturalBlink()

    def infer_raw(self, mp_image: mp.Image, ts_ms: int) -> RawFaceInference:
        """Ejecuta detección cruda en MediaPipe sin alterar aún los filtros."""
        res = self._detector.detect_for_video(mp_image, ts_ms)
        has_lms = bool(res.face_landmarks)
        has_blend = _extract_blendshape_vector(res, self._raw_blend)
        detected = has_lms or has_blend

        if has_lms:
            flms = res.face_landmarks[0]
            limit = min(FACE_LANDMARK_COUNT, len(flms))
            w, h = float(mp_image.width), float(mp_image.height)
            for j in range(limit):
                self._raw_image[j, 0] = flms[j].x
                self._raw_image[j, 1] = flms[j].y
                # x, y, z en píxeles (z va en la escala de x): distancias sin deformar.
                self._raw_xyz[j, 0] = flms[j].x * w
                self._raw_xyz[j, 1] = flms[j].y * h
                self._raw_xyz[j, 2] = flms[j].z * w
            if limit == FACE_LANDMARK_COUNT:
                self._raw_blend[_GAP_I] = lip_gap_ratio(self._raw_xyz)

        head_rot: np.ndarray | None = None
        raw_euler: np.ndarray | None = None
        if res.facial_transformation_matrixes:
            mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float32)
            head_rot = mat[:3, :3].copy()
            raw_euler = rotation_matrix_to_euler_deg(head_rot)

        return RawFaceInference(
            detected=detected,
            has_landmarks=has_lms,
            has_blendshapes=has_blend,
            raw_image=self._raw_image,
            head_rot=head_rot,
            raw_euler=raw_euler,
        )

    def _reset_filters(self) -> None:
        self._blend_filter.reset()
        self._image_filter.reset()
        self._euler_filter.reset()

    def empty_output(self, timestamp_s: float = 0.0) -> FaceOutput:
        self._has_valid = False
        self._reset_filters()
        self._raw_blend.fill(0.0)
        self._held_blend.fill(0.0)
        self._held_euler.fill(0.0)
        self._held_rot = None

        blink = self._auto_blink.value(timestamp_s)
        blend_dict = {key: 0.0 for key in BLENDSHAPE_KEYS}
        blend_dict["eyeBlinkLeft"] = blink
        blend_dict["eyeBlinkRight"] = blink
        return FaceOutput(
            detected=False,
            face_image=self._raw_image,
            blendshapes=blend_dict,
            head_rotation_matrix=None,
            head_euler_deg=self._held_euler,
            gaze_xy=(0.0, 0.0),
            pose_confidence=0.0,
        )

    def stabilize(
        self,
        raw: RawFaceInference,
        ts_s: float,
        occlusion: OcclusionState | None = None,
    ) -> FaceOutput:
        """Aplica suavizado One Euro, congelamiento por oclusión y Hold & Decay."""
        dt = 0.033 if self._last_step_ts is None else max(0.0, min(0.2, ts_s - self._last_step_ts))
        self._last_step_ts = float(ts_s)
        occ = occlusion or OcclusionState(False, False)

        if raw.detected:
            smooth_image = (
                self._image_filter(raw.raw_image, ts_s) if raw.has_landmarks else self._raw_image
            )
            if not raw.has_landmarks:
                self._image_filter.reset()

            if occ.hand_over_face and self._has_valid:
                # Mano tapando cara: amortiguamos fuertemente para evitar temblor en ojos/cabeza.
                if raw.raw_euler is not None:
                    diff = float(np.linalg.norm(raw.raw_euler - self._held_euler))
                    if diff < 18.0:
                        self._held_euler += (raw.raw_euler - self._held_euler) * 0.08
                self._held_blend += (self._raw_blend - self._held_blend) * 0.15
                if occ.hand_over_mouth:
                    jaw_i = BLENDSHAPE_INDEX["jawOpen"]
                    self._held_blend[jaw_i] *= 0.5
                    self._held_blend[_GAP_I] *= 0.5  # Los labios bajo la mano son inventados
            else:
                smooth_blend = self._blend_filter(self._raw_blend, ts_s)
                np.copyto(self._held_blend, smooth_blend)
                if occ.hand_over_mouth:
                    self._held_blend[BLENDSHAPE_INDEX["jawOpen"]] = 0.0
                    self._held_blend[_GAP_I] = 0.0

                if raw.raw_euler is not None:
                    np.copyto(self._raw_euler, raw.raw_euler)
                    smooth_euler = self._euler_filter(self._raw_euler, ts_s)
                    np.copyto(self._held_euler, smooth_euler)
                    self._held_rot = raw.head_rot
                else:
                    self._euler_filter.reset()

                self._has_valid = True
                self._last_valid_ts = float(ts_s)

            blend_dict = {
                key: float(np.clip(self._held_blend[idx], 0.0, 1.0))
                for idx, key in enumerate(BLENDSHAPE_KEYS)
            }
            return FaceOutput(
                detected=True,
                face_image=smooth_image,
                blendshapes=blend_dict,
                head_rotation_matrix=self._held_rot,
                head_euler_deg=self._held_euler.copy(),
                gaze_xy=estimate_gaze_xy(blend_dict),
                pose_confidence=1.0,
                lips_gap=float(max(0.0, self._held_blend[_GAP_I])),
            )

        # Cara no detectada en este frame: aplicamos Hold & Decay antes de volver a Pose/neutro.
        if not self._has_valid:
            return self.empty_output(ts_s)

        elapsed_lost = float(ts_s) - self._last_valid_ts
        if elapsed_lost <= self.HOLD_WINDOW_S:
            pose_conf = 1.0
        elif elapsed_lost <= self.DECAY_END_S:
            decay = math.exp(-3.2 * dt)
            self._held_euler *= decay
            self._held_blend *= decay
            t_norm = (elapsed_lost - self.HOLD_WINDOW_S) / (self.DECAY_END_S - self.HOLD_WINDOW_S)
            pose_conf = float(np.clip(1.0 - t_norm, 0.0, 1.0))
        else:
            return self.empty_output(ts_s)

        blink_auto = self._auto_blink.value(ts_s)
        blend_dict = {
            key: float(np.clip(self._held_blend[idx], 0.0, 1.0))
            for idx, key in enumerate(BLENDSHAPE_KEYS)
        }
        if blink_auto > 0.0:
            blend_dict["eyeBlinkLeft"] = max(blend_dict["eyeBlinkLeft"], blink_auto)
            blend_dict["eyeBlinkRight"] = max(blend_dict["eyeBlinkRight"], blink_auto)

        return FaceOutput(
            detected=False,
            face_image=self._raw_image,
            blendshapes=blend_dict,
            head_rotation_matrix=self._held_rot,
            head_euler_deg=self._held_euler.copy(),
            gaze_xy=estimate_gaze_xy(blend_dict),
            pose_confidence=pose_conf,
            lips_gap=float(max(0.0, self._held_blend[_GAP_I])),
        )

    def detect(
        self,
        mp_image: mp.Image,
        ts_ms: int,
        ts_s: float,
        occlusion: OcclusionState | None = None,
    ) -> FaceOutput:
        raw = self.infer_raw(mp_image, ts_ms)
        return self.stabilize(raw, ts_s, occlusion)

    def close(self) -> None:
        self._detector.close()
