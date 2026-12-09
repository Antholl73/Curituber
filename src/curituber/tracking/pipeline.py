"""Orquestador unificado del pipeline de tracking (pose + manos + cara + lip-sync)."""

from __future__ import annotations

from pathlib import Path
import time
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from curituber.assets.models import MODEL_SPECS, ensure_models, get_models_dir
from curituber.core.filters import VectorOneEuroFilter
from curituber.core.topology import (
    BLENDSHAPE_KEYS,
    FACE_LANDMARK_COUNT,
    HAND_LANDMARK_COUNT,
    LEFT_WRIST,
    POSE_LANDMARK_COUNT,
    RIGHT_WRIST,
)
from curituber.core.types import PostureMode, TrackingFrame
from curituber.tracking.face import FaceOutput, FaceTracker
from curituber.tracking.hands import HandsOutput, HandTracker
from curituber.tracking.posture import PostureAnalyzer


class BodyFaceTracker:
    """Pipeline ligero de seguimiento 3D de cuerpo completo, manos y cara."""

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
        paths = (
            ensure_models(required_keys, models_dir=target_dir)
            if auto_download
            else {k: target_dir / MODEL_SPECS[k].filename for k in required_keys}
        )

        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(paths[pose_key])),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._pose_detector = mp_vision.PoseLandmarker.create_from_options(pose_opts)
        self._face_tracker = FaceTracker(paths["face"]) if enable_face else None
        self._hand_tracker = HandTracker(paths["hand"]) if hands_mode != "off" else None
        self._posture = PostureAnalyzer()

        self._world_filter = VectorOneEuroFilter(
            (POSE_LANDMARK_COUNT, 3), min_cutoff=min_cutoff, beta=beta
        )
        self._image_filter = VectorOneEuroFilter(
            (POSE_LANDMARK_COUNT, 2), min_cutoff=2.2, beta=0.45
        )
        self._raw_world = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
        self._raw_image = np.zeros((POSE_LANDMARK_COUNT, 2), dtype=np.float32)
        self._visibility = np.zeros((POSE_LANDMARK_COUNT,), dtype=np.float32)
        self._last_ts_ms = -1

        empty_hw = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
        empty_hi = np.zeros((HAND_LANDMARK_COUNT, 2), dtype=np.float32)
        self._empty_hands = HandsOutput(
            False, False, empty_hw, empty_hi, empty_hw, empty_hi, 0.0, 0.0
        )
        self._empty_face = FaceOutput(
            False,
            np.zeros((FACE_LANDMARK_COUNT, 2), dtype=np.float32),
            {k: 0.0 for k in BLENDSHAPE_KEYS},
            None,
            np.zeros((3,), dtype=np.float32),
            (0.0, 0.0),
        )

    def _should_track_hands(
        self,
        pose_detected: bool,
        posture_mode: PostureMode,
        pose_image: np.ndarray,
    ) -> bool:
        if self._hand_tracker is None or self.hands_mode == "off":
            return False
        if self.hands_mode == "always" or posture_mode != PostureMode.FULL_BODY:
            return True
        if not pose_detected:
            return True

        for wrist_idx in (LEFT_WRIST, RIGHT_WRIST):
            vis = float(self._visibility[wrist_idx])
            wx, wy = float(pose_image[wrist_idx, 0]), float(pose_image[wrist_idx, 1])
            if vis >= 0.4 and 0.0 <= wx <= 1.0 and 0.0 <= wy <= 0.98:
                return True
        return False

    def _detect_pose(
        self,
        mp_image: mp.Image,
        ts_ms: int,
        ts_s: float,
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        pose_res = self._pose_detector.detect_for_video(mp_image, ts_ms)
        if not (pose_res.pose_world_landmarks and pose_res.pose_landmarks):
            self._visibility.fill(0.0)
            self._world_filter.reset()
            self._image_filter.reset()
            return False, self._raw_world, self._raw_image

        world_lms = pose_res.pose_world_landmarks[0]
        image_lms = pose_res.pose_landmarks[0]
        for i in range(POSE_LANDMARK_COUNT):
            wl = world_lms[i]
            il = image_lms[i]
            self._raw_world[i, 0] = wl.x
            self._raw_world[i, 1] = wl.y
            self._raw_world[i, 2] = wl.z
            self._raw_image[i, 0] = il.x
            self._raw_image[i, 1] = il.y
            self._visibility[i] = float(il.visibility if il.visibility is not None else 0.0)

        return (
            True,
            self._world_filter(self._raw_world, ts_s),
            self._image_filter(self._raw_image, ts_s),
        )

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
        pose_detected, smooth_world, smooth_image = self._detect_pose(mp_image, ts_ms, ts_s)

        posture_state = self._posture.update(
            pose_detected=pose_detected,
            world_landmarks=smooth_world if pose_detected else None,
            image_landmarks=smooth_image if pose_detected else None,
            visibility=self._visibility if pose_detected else None,
            timestamp_s=ts_s,
        )

        if self._hand_tracker is not None and self._should_track_hands(
            pose_detected, posture_state.mode, smooth_image
        ):
            hands = self._hand_tracker.detect(
                mp_image, ts_ms, ts_s, pose_detected, smooth_image, self._visibility
            )
        elif self._hand_tracker is not None:
            hands = self._hand_tracker.reset()
        else:
            hands = self._empty_hands

        face = (
            self._face_tracker.detect(mp_image, ts_ms, ts_s)
            if self._face_tracker is not None
            else self._empty_face
        )

        mic_val = float(np.clip(mic_mouth_open, 0.0, 1.0))
        vis_jaw = face.blendshapes.get("jawOpen", 0.0)
        effective_mouth = (
            float(np.clip(max(vis_jaw, mic_val * 0.85), 0.0, 1.0))
            if face.detected
            else mic_val
        )

        return TrackingFrame(
            timestamp_s=ts_s,
            pose_detected=pose_detected,
            face_detected=face.detected,
            left_hand_detected=hands.left_detected,
            right_hand_detected=hands.right_detected,
            pose_world=smooth_world,
            pose_image=smooth_image,
            pose_visibility=self._visibility,
            left_hand_world=hands.left_world,
            left_hand_image=hands.left_image,
            right_hand_world=hands.right_world,
            right_hand_image=hands.right_image,
            left_hand_openness=hands.left_openness,
            right_hand_openness=hands.right_openness,
            face_image=face.face_image,
            face_blendshapes=face.blendshapes,
            mic_mouth_open=mic_val,
            mouth_open_effective=effective_mouth,
            head_rotation_matrix=face.head_rotation_matrix,
            head_euler_deg=face.head_euler_deg,
            gaze_xy=face.gaze_xy,
            posture=posture_state,
        )

    def close(self) -> None:
        self._pose_detector.close()
        if self._hand_tracker is not None:
            self._hand_tracker.close()
        if self._face_tracker is not None:
            self._face_tracker.close()

    def __enter__(self) -> BodyFaceTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
