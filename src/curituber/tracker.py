"""Tracker 3D en tiempo real usando MediaPipe Tasks (cuerpo, manos y cara)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from scipy.spatial.transform import Rotation

from curituber.filters import VectorOneEuroFilter
from curituber.models import MODEL_SPECS, ensure_models, get_models_dir
from curituber.posture import (
    LEFT_WRIST,
    RIGHT_WRIST,
    PostureAnalyzer,
    PostureMode,
    PostureState,
)


# 51 blendshapes ARKit entregados por MediaPipe FaceLandmarker (excluye '_neutral').
BLENDSHAPE_KEYS: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
)
_BLENDSHAPE_INDEX: dict[str, int] = {name: i for i, name in enumerate(BLENDSHAPE_KEYS)}

FACE_LANDMARK_COUNT = 478

# Conexiones principales del cuerpo para diagnóstico en Hito 1
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)

# Topología estándar de 21 landmarks de MediaPipe Hand
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)

_FACE_CONNS = mp_vision.FaceLandmarksConnections
FACE_OVAL_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (c.start, c.end) for c in _FACE_CONNS.FACE_LANDMARKS_FACE_OVAL
)
FACE_LIPS_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (c.start, c.end) for c in _FACE_CONNS.FACE_LANDMARKS_LIPS
)
FACE_EYE_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (c.start, c.end)
    for c in (*_FACE_CONNS.FACE_LANDMARKS_LEFT_EYE, *_FACE_CONNS.FACE_LANDMARKS_RIGHT_EYE)
)
FACE_IRIS_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (c.start, c.end)
    for c in (*_FACE_CONNS.FACE_LANDMARKS_LEFT_IRIS, *_FACE_CONNS.FACE_LANDMARKS_RIGHT_IRIS)
)
FACE_EYEBROW_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (c.start, c.end)
    for c in (*_FACE_CONNS.FACE_LANDMARKS_LEFT_EYEBROW, *_FACE_CONNS.FACE_LANDMARKS_RIGHT_EYEBROW)
)

_FINGERTIP_INDICES = (4, 8, 12, 16, 20)


@dataclass
class TrackingFrame:
    """Salida unificada por frame del tracker 3D (Hito 1)."""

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
    gaze_xy: tuple[float, float]  # mirada horizontal/vertical aproximada en [-1, 1]
    posture: PostureState


def _extract_blendshape_vector(
    result: mp_vision.FaceLandmarkerResult,
    out: np.ndarray,
) -> bool:
    """Rellena `out` con los 51 blendshapes ARKit y devuelve si hubo detección."""
    if not result.face_blendshapes:
        out.fill(0.0)
        return False

    out.fill(0.0)
    for cat in result.face_blendshapes[0]:
        idx = _BLENDSHAPE_INDEX.get(cat.category_name)
        if idx is not None:
            out[idx] = float(cat.score)
    return True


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


def estimate_hand_openness(hand_world: np.ndarray) -> float:
    """Calcula apertura aproximada de la mano en [0, 1] usando escala de palma y puntas."""
    wrist = hand_world[0]
    palm_size = float(np.linalg.norm(hand_world[9] - wrist))
    if palm_size < 1e-4:
        return 0.0

    tip_dists = [float(np.linalg.norm(hand_world[idx] - wrist)) for idx in _FINGERTIP_INDICES]
    ratio = (sum(tip_dists) / len(tip_dists)) / palm_size
    # Mano cerrada suele rondar ~0.9-1.15x tamaño palma; abierta ~1.85-2.1x.
    return float(np.clip((ratio - 1.05) / 0.85, 0.0, 1.0))


def assign_detected_hands(
    hand_result: mp_vision.HandLandmarkerResult,
    pose_detected: bool,
    pose_image: np.ndarray,
    pose_visibility: np.ndarray,
) -> tuple[int | None, int | None]:
    """Asocia cada mano detectada a índice izquierdo/derecho usando muñecas de pose."""
    n = len(hand_result.hand_landmarks)
    if n == 0:
        return None, None

    left_wrist_ok = pose_detected and float(pose_visibility[LEFT_WRIST]) >= 0.35
    right_wrist_ok = pose_detected and float(pose_visibility[RIGHT_WRIST]) >= 0.35

    if left_wrist_ok and right_wrist_ok:
        candidates: list[tuple[float, int, str]] = []
        lw = pose_image[LEFT_WRIST]
        rw = pose_image[RIGHT_WRIST]
        for idx, lms in enumerate(hand_result.hand_landmarks):
            wx, wy = float(lms[0].x), float(lms[0].y)
            dl = (wx - float(lw[0])) ** 2 + (wy - float(lw[1])) ** 2
            dr = (wx - float(rw[0])) ** 2 + (wy - float(rw[1])) ** 2
            candidates.append((dl, idx, "left"))
            candidates.append((dr, idx, "right"))
        candidates.sort(key=lambda item: item[0])

        left_idx: int | None = None
        right_idx: int | None = None
        used: set[int] = set()
        for dist2, idx, side in candidates:
            if idx in used or dist2 > 0.12:
                continue
            if side == "left" and left_idx is None:
                left_idx = idx
                used.add(idx)
            elif side == "right" and right_idx is None:
                right_idx = idx
                used.add(idx)
        if left_idx is not None or right_idx is not None:
            return left_idx, right_idx

    # Respaldo usando la etiqueta de lateralidad cuando las muñecas de pose no están visibles.
    left_idx = None
    right_idx = None
    for idx in range(n):
        label = (
            hand_result.handedness[idx][0].category_name.lower()
            if idx < len(hand_result.handedness) and hand_result.handedness[idx]
            else ""
        )
        if label == "left" and left_idx is None:
            left_idx = idx
        elif label == "right" and right_idx is None:
            right_idx = idx
        elif left_idx is None:
            left_idx = idx
        elif right_idx is None:
            right_idx = idx
    return left_idx, right_idx


def _copy_hand_landmarks(
    hand_result: mp_vision.HandLandmarkerResult,
    idx: int,
    raw_world: np.ndarray,
    raw_image: np.ndarray,
) -> None:
    img_lms = hand_result.hand_landmarks[idx]
    has_world = idx < len(hand_result.hand_world_landmarks)
    wld_lms = hand_result.hand_world_landmarks[idx] if has_world else img_lms
    for j in range(21):
        wl = wld_lms[j]
        il = img_lms[j]
        raw_world[j, 0] = wl.x
        raw_world[j, 1] = wl.y
        raw_world[j, 2] = wl.z
        raw_image[j, 0] = il.x
        raw_image[j, 1] = il.y


class BodyFaceTracker:
    """Pipeline ligero de seguimiento 3D de cuerpo completo, manos y expresiones faciales."""

    def __init__(
        self,
        pose_variant: str = "lite",
        enable_face: bool = True,
        hands_mode: str = "auto",
        models_dir: Path | None = None,
        auto_download: bool = True,
        min_cutoff: float = 1.8,
        beta: float = 0.12,
    ) -> None:
        if hands_mode not in ("auto", "always", "off"):
            raise ValueError(f"hands_mode inválido: {hands_mode}")

        self.hands_mode = hands_mode
        pose_key = "pose_full" if pose_variant == "full" else "pose_lite"
        required_keys = [pose_key]
        if enable_face:
            required_keys.append("face")
        if hands_mode != "off":
            required_keys.append("hand")

        target_dir = get_models_dir(models_dir)
        if auto_download:
            paths = ensure_models(required_keys, models_dir=target_dir)
        else:
            paths = {k: target_dir / MODEL_SPECS[k].filename for k in required_keys}

        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(paths[pose_key])),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._pose_detector = mp_vision.PoseLandmarker.create_from_options(pose_opts)

        self._face_detector: mp_vision.FaceLandmarker | None = None
        if enable_face:
            face_opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(paths["face"])),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._face_detector = mp_vision.FaceLandmarker.create_from_options(face_opts)

        self._hand_detector: mp_vision.HandLandmarker | None = None
        if hands_mode != "off":
            hand_opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(paths["hand"])),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._hand_detector = mp_vision.HandLandmarker.create_from_options(hand_opts)

        self._posture = PostureAnalyzer()
        self._world_filter = VectorOneEuroFilter((33, 3), min_cutoff=min_cutoff, beta=beta)
        self._image_filter = VectorOneEuroFilter((33, 2), min_cutoff=2.2, beta=0.45)
        self._blend_filter = VectorOneEuroFilter(
            (len(BLENDSHAPE_KEYS),), min_cutoff=2.4, beta=0.06
        )
        self._face_image_filter = VectorOneEuroFilter(
            (FACE_LANDMARK_COUNT, 2), min_cutoff=2.4, beta=0.06
        )
        self._head_euler_filter = VectorOneEuroFilter((3,), min_cutoff=1.8, beta=0.04)
        self._left_hand_world_filter = VectorOneEuroFilter((21, 3), min_cutoff=1.8, beta=0.06)
        self._left_hand_image_filter = VectorOneEuroFilter((21, 2), min_cutoff=2.2, beta=0.06)
        self._right_hand_world_filter = VectorOneEuroFilter((21, 3), min_cutoff=1.8, beta=0.06)
        self._right_hand_image_filter = VectorOneEuroFilter((21, 2), min_cutoff=2.2, beta=0.06)

        # Buffers reutilizables (cero asignaciones por frame)
        self._raw_world = np.zeros((33, 3), dtype=np.float32)
        self._raw_image = np.zeros((33, 2), dtype=np.float32)
        self._visibility = np.zeros((33,), dtype=np.float32)
        self._raw_blend = np.zeros((len(BLENDSHAPE_KEYS),), dtype=np.float32)
        self._raw_face_image = np.zeros((FACE_LANDMARK_COUNT, 2), dtype=np.float32)
        self._raw_head_euler = np.zeros((3,), dtype=np.float32)
        self._raw_left_hand_world = np.zeros((21, 3), dtype=np.float32)
        self._raw_left_hand_image = np.zeros((21, 2), dtype=np.float32)
        self._raw_right_hand_world = np.zeros((21, 3), dtype=np.float32)
        self._raw_right_hand_image = np.zeros((21, 2), dtype=np.float32)
        self._last_ts_ms = -1

    def _should_track_hands(
        self,
        pose_detected: bool,
        posture_mode: PostureMode,
        pose_image: np.ndarray,
    ) -> bool:
        if self._hand_detector is None or self.hands_mode == "off":
            return False
        if self.hands_mode == "always" or posture_mode != PostureMode.FULL_BODY:
            return True
        if not pose_detected:
            return True

        # En cuerpo completo solo activamos HandLandmarker si alguna muñeca entra en cuadro.
        for wrist_idx in (LEFT_WRIST, RIGHT_WRIST):
            vis = float(self._visibility[wrist_idx])
            wx, wy = float(pose_image[wrist_idx, 0]), float(pose_image[wrist_idx, 1])
            if vis >= 0.4 and 0.0 <= wx <= 1.0 and 0.0 <= wy <= 0.98:
                return True
        return False

    def process_rgb(
        self,
        rgb_frame: np.ndarray,
        timestamp_s: float | None = None,
        mic_mouth_open: float = 0.0,
    ) -> TrackingFrame:
        """Ejecuta pose + manos + cara sobre un frame RGB uint8 y aplica suavizado."""
        ts_s = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        ts_ms = int(ts_s * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        pose_res = self._pose_detector.detect_for_video(mp_image, ts_ms)
        pose_detected = bool(pose_res.pose_world_landmarks and pose_res.pose_landmarks)

        if pose_detected:
            world_lms = pose_res.pose_world_landmarks[0]
            image_lms = pose_res.pose_landmarks[0]
            for i in range(33):
                wl = world_lms[i]
                il = image_lms[i]
                self._raw_world[i, 0] = wl.x
                self._raw_world[i, 1] = wl.y
                self._raw_world[i, 2] = wl.z
                self._raw_image[i, 0] = il.x
                self._raw_image[i, 1] = il.y
                vis = il.visibility if il.visibility is not None else 0.0
                self._visibility[i] = float(vis)

            smooth_world = self._world_filter(self._raw_world, ts_s)
            smooth_image = self._image_filter(self._raw_image, ts_s)
        else:
            self._visibility.fill(0.0)
            self._world_filter.reset()
            self._image_filter.reset()
            smooth_world = self._raw_world
            smooth_image = self._raw_image

        posture_state = self._posture.update(
            pose_detected=pose_detected,
            world_landmarks=smooth_world if pose_detected else None,
            image_landmarks=smooth_image if pose_detected else None,
            visibility=self._visibility if pose_detected else None,
            timestamp_s=ts_s,
        )

        left_hand_detected = False
        right_hand_detected = False
        smooth_lh_world = self._raw_left_hand_world
        smooth_lh_image = self._raw_left_hand_image
        smooth_rh_world = self._raw_right_hand_world
        smooth_rh_image = self._raw_right_hand_image
        left_open = 0.0
        right_open = 0.0

        if self._should_track_hands(pose_detected, posture_state.mode, smooth_image):
            assert self._hand_detector is not None
            hand_res = self._hand_detector.detect_for_video(mp_image, ts_ms)
            left_idx, right_idx = assign_detected_hands(
                hand_res, pose_detected, smooth_image, self._visibility
            )
            if left_idx is not None:
                left_hand_detected = True
                _copy_hand_landmarks(
                    hand_res, left_idx, self._raw_left_hand_world, self._raw_left_hand_image
                )
                smooth_lh_world = self._left_hand_world_filter(self._raw_left_hand_world, ts_s)
                smooth_lh_image = self._left_hand_image_filter(self._raw_left_hand_image, ts_s)
                left_open = estimate_hand_openness(smooth_lh_world)
            else:
                self._left_hand_world_filter.reset()
                self._left_hand_image_filter.reset()

            if right_idx is not None:
                right_hand_detected = True
                _copy_hand_landmarks(
                    hand_res, right_idx, self._raw_right_hand_world, self._raw_right_hand_image
                )
                smooth_rh_world = self._right_hand_world_filter(self._raw_right_hand_world, ts_s)
                smooth_rh_image = self._right_hand_image_filter(self._raw_right_hand_image, ts_s)
                right_open = estimate_hand_openness(smooth_rh_world)
            else:
                self._right_hand_world_filter.reset()
                self._right_hand_image_filter.reset()
        else:
            self._left_hand_world_filter.reset()
            self._left_hand_image_filter.reset()
            self._right_hand_world_filter.reset()
            self._right_hand_image_filter.reset()

        face_detected = False
        head_rot: np.ndarray | None = None
        smooth_face_image = self._raw_face_image
        smooth_head_euler = self._raw_head_euler

        if self._face_detector is not None:
            face_res = self._face_detector.detect_for_video(mp_image, ts_ms)
            has_lms = bool(face_res.face_landmarks)
            has_blend = _extract_blendshape_vector(face_res, self._raw_blend)
            face_detected = has_lms or has_blend
            if face_detected:
                smooth_blend = self._blend_filter(self._raw_blend, ts_s)
                if has_lms:
                    flms = face_res.face_landmarks[0]
                    limit = min(FACE_LANDMARK_COUNT, len(flms))
                    for j in range(limit):
                        self._raw_face_image[j, 0] = flms[j].x
                        self._raw_face_image[j, 1] = flms[j].y
                    smooth_face_image = self._face_image_filter(self._raw_face_image, ts_s)
                else:
                    self._face_image_filter.reset()

                if face_res.facial_transformation_matrixes:
                    mat = np.asarray(face_res.facial_transformation_matrixes[0], dtype=np.float32)
                    head_rot = mat[:3, :3].copy()
                    np.copyto(self._raw_head_euler, rotation_matrix_to_euler_deg(head_rot))
                    smooth_head_euler = self._head_euler_filter(self._raw_head_euler, ts_s)
                else:
                    self._head_euler_filter.reset()
            else:
                self._blend_filter.reset()
                self._face_image_filter.reset()
                self._head_euler_filter.reset()
                smooth_blend = self._raw_blend
        else:
            smooth_blend = self._raw_blend

        blend_dict = {
            key: float(np.clip(smooth_blend[idx], 0.0, 1.0))
            for idx, key in enumerate(BLENDSHAPE_KEYS)
        }
        mic_val = float(np.clip(mic_mouth_open, 0.0, 1.0))
        vis_jaw = blend_dict.get("jawOpen", 0.0)
        effective_mouth = (
            float(np.clip(max(vis_jaw, mic_val * 0.85), 0.0, 1.0))
            if face_detected
            else mic_val
        )

        return TrackingFrame(
            timestamp_s=ts_s,
            pose_detected=pose_detected,
            face_detected=face_detected,
            left_hand_detected=left_hand_detected,
            right_hand_detected=right_hand_detected,
            pose_world=smooth_world,
            pose_image=smooth_image,
            pose_visibility=self._visibility,
            left_hand_world=smooth_lh_world,
            left_hand_image=smooth_lh_image,
            right_hand_world=smooth_rh_world,
            right_hand_image=smooth_rh_image,
            left_hand_openness=left_open,
            right_hand_openness=right_open,
            face_image=smooth_face_image,
            face_blendshapes=blend_dict,
            mic_mouth_open=mic_val,
            mouth_open_effective=effective_mouth,
            head_rotation_matrix=head_rot,
            head_euler_deg=smooth_head_euler,
            gaze_xy=estimate_gaze_xy(blend_dict),
            posture=posture_state,
        )

    def close(self) -> None:
        self._pose_detector.close()
        if self._hand_detector is not None:
            self._hand_detector.close()
        if self._face_detector is not None:
            self._face_detector.close()

    def __enter__(self) -> BodyFaceTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
