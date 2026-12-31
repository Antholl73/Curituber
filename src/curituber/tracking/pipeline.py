"""Orquestador unificado del pipeline de tracking (pose + manos + cara + lip-sync)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Self

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from curituber.assets.models import MODEL_SPECS, ensure_models, get_models_dir
from curituber.core.filters import LIMB_D_CUTOFF, VectorOneEuroFilter
from curituber.core.topology import (
    BLENDSHAPE_KEYS,
    FACE_LANDMARK_COUNT,
    HAND_LANDMARK_COUNT,
    LEFT_WRIST,
    POSE_LANDMARK_COUNT,
    RIGHT_WRIST,
)
from curituber.core.types import PostureMode, TrackingFrame
from curituber.tracking.arm_fusion import ArmFusion
from curituber.tracking.face import FaceOutput, FaceTracker, RawFaceInference
from curituber.tracking.hands import HandsOutput, HandTracker
from curituber.tracking.mouth import openness_from_lips
from curituber.tracking.occlusion import OcclusionDetector, OcclusionState
from curituber.tracking.posture import PostureAnalyzer
from curituber.tracking.wrist_guard import PoseWristGuard


class BodyFaceTracker:
    """Pipeline ligero de seguimiento 3D de cuerpo completo, manos y cara."""

    POSE_HOLD_WINDOW_S = 0.22
    # Sin nadie delante de la cámara durante `ABSENT_TO_THROTTLE_S`, los modelos vuelven a buscar
    # solo 1 de cada `SEARCH_EVERY` frames (≤ 66 ms de espera a 30 FPS). En los frames saltados se
    # reutilizan sus últimas lecturas vacías: el resto del pipeline (filtros, boca por micrófono,
    # respiración del avatar) ve lo mismo que si hubieran corrido sin encontrar nada. Con alguien
    # delante corren en cada frame, como siempre: saltar frames con una mano a medio ver la pierde.
    SEARCH_EVERY = 3
    ABSENT_TO_THROTTLE_S = 2.0

    def __init__(
        self,
        pose_variant: str = "lite",
        enable_face: bool = True,
        hands_mode: str = "auto",
        models_dir: Path | None = None,
        auto_download: bool = True,
        min_cutoff: float = 1.2,
        beta: float = 2.5,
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
            min_pose_detection_confidence=0.40,
            min_pose_presence_confidence=0.30,
            min_tracking_confidence=0.28,
        )
        self._pose_detector = mp_vision.PoseLandmarker.create_from_options(pose_opts)
        self._face_tracker = FaceTracker(paths["face"]) if enable_face else None
        self._hand_tracker = HandTracker(paths["hand"]) if hands_mode != "off" else None
        self._posture = PostureAnalyzer()
        self._occlusion = OcclusionDetector()
        self._wrist_guard = PoseWristGuard()
        self._arm_fusion = ArmFusion()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="curituber-track")
        self._track_hands_next = self._hand_tracker is not None and hands_mode != "off"

        self._world_filter = VectorOneEuroFilter(
            (POSE_LANDMARK_COUNT, 3),
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=LIMB_D_CUTOFF,
        )
        self._image_filter = VectorOneEuroFilter(
            (POSE_LANDMARK_COUNT, 2), min_cutoff=1.6, beta=7.0, d_cutoff=LIMB_D_CUTOFF
        )
        self._raw_world = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
        self._raw_image = np.zeros((POSE_LANDMARK_COUNT, 2), dtype=np.float32)
        self._smooth_world = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
        self._smooth_image = np.zeros((POSE_LANDMARK_COUNT, 2), dtype=np.float32)
        self._visibility = np.zeros((POSE_LANDMARK_COUNT,), dtype=np.float32)
        self._has_pose_valid = False
        self._last_pose_valid_ts = -1e9
        self._last_ts_ms = -1

        # Estado de la búsqueda espaciada sin nadie delante (ver `SEARCH_EVERY`).
        self._frame_index = 0
        self._absent_since: float | None = None
        self._last_search = 0
        self._empty_pose_res: mp_vision.PoseLandmarkerResult | None = None
        self._empty_face_raw: RawFaceInference | None = None
        self._empty_hand_res: mp_vision.HandLandmarkerResult | None = None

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

    def _search_due(self, ts_s: float) -> bool:
        """Los modelos corren en cada frame salvo si lleva un rato sin haber nadie delante."""
        if (
            self._absent_since is None
            or ts_s - self._absent_since < self.ABSENT_TO_THROTTLE_S
            or self._empty_pose_res is None
            or (self._face_tracker is not None and self._empty_face_raw is None)
            or (self._hand_tracker is not None and self._empty_hand_res is None)
        ):
            return True
        return self._frame_index - self._last_search >= self.SEARCH_EVERY

    def _note_search(
        self,
        pose_res: mp_vision.PoseLandmarkerResult,
        raw_face: RawFaceInference | None,
        hand_res: mp_vision.HandLandmarkerResult | None,
        ts_s: float,
    ) -> None:
        """Apunta lecturas reales: guarda las vacías y cuánto lleva sin cuerpo, cara ni manos."""
        self._last_search = self._frame_index
        pose_seen = bool(pose_res.pose_landmarks)
        face_seen = raw_face is not None and raw_face.detected
        hands_seen = hand_res is not None and bool(hand_res.hand_landmarks)
        if not pose_seen:
            self._empty_pose_res = pose_res
        if raw_face is not None and not face_seen:
            self._empty_face_raw = raw_face
        if hand_res is not None and not hands_seen:
            self._empty_hand_res = hand_res
        if pose_seen or face_seen or hands_seen:
            self._absent_since = None
        elif self._absent_since is None:
            self._absent_since = ts_s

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

    def _apply_pose_result(
        self,
        pose_res: mp_vision.PoseLandmarkerResult,
        ts_s: float,
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        if not (pose_res.pose_world_landmarks and pose_res.pose_landmarks):
            if (
                self._has_pose_valid
                and (ts_s - self._last_pose_valid_ts) <= self.POSE_HOLD_WINDOW_S
            ):
                return True, self._smooth_world, self._smooth_image
            self._has_pose_valid = False
            self._last_pose_valid_ts = -1e9
            self._wrist_guard.reset()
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

        self._wrist_guard.apply(self._raw_image, self._raw_world, self._visibility, ts_s)
        np.copyto(self._smooth_world, self._world_filter(self._raw_world, ts_s))
        np.copyto(self._smooth_image, self._image_filter(self._raw_image, ts_s))
        self._has_pose_valid = True
        self._last_pose_valid_ts = float(ts_s)
        return True, self._smooth_world, self._smooth_image

    def process_rgb(
        self,
        rgb_frame: np.ndarray,
        timestamp_s: float | None = None,
        mic_mouth_open: float = 0.0,
    ) -> TrackingFrame:
        """Ejecuta pose + manos + cara en paralelo sobre RGB uint8 y estabiliza filtros."""
        ts_s = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        ts_ms = int(ts_s * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self._frame_index += 1
        search_due = self._search_due(ts_s)
        run_hands = self._hand_tracker is not None and self._track_hands_next and search_due

        hand_future = (
            self._pool.submit(self._hand_tracker.infer_raw, mp_image, ts_ms)
            if run_hands and self._hand_tracker is not None
            else None
        )
        face_future = (
            self._pool.submit(self._face_tracker.infer_raw, mp_image, ts_ms)
            if self._face_tracker is not None and search_due
            else None
        )
        if search_due:
            pose_res = self._pose_detector.detect_for_video(mp_image, ts_ms)
        else:  # Sin nadie delante: se repite la última lectura vacía (ver `SEARCH_EVERY`)
            assert self._empty_pose_res is not None
            pose_res = self._empty_pose_res
        hand_raw = hand_future.result() if hand_future is not None else None
        hand_run = hand_raw  # Lectura real de manos de este frame (None si no corrió)
        raw_face = face_future.result() if face_future is not None else None
        if not search_due and self._face_tracker is not None:
            raw_face = self._empty_face_raw

        pose_detected, smooth_world, smooth_image = self._apply_pose_result(pose_res, ts_s)

        posture_state = self._posture.update(
            pose_detected=pose_detected,
            world_landmarks=smooth_world if pose_detected else None,
            image_landmarks=smooth_image if pose_detected else None,
            visibility=self._visibility if pose_detected else None,
            timestamp_s=ts_s,
        )

        image_aspect = float(rgb_frame.shape[1]) / float(max(1, rgb_frame.shape[0]))
        should_hands = self._should_track_hands(pose_detected, posture_state.mode, smooth_image)
        if self._hand_tracker is not None and should_hands:
            if hand_raw is None and search_due:
                hand_raw = self._hand_tracker.infer_raw(mp_image, ts_ms)
                hand_run = hand_raw
            elif hand_raw is None:  # Sin nadie delante: se repite la última lectura vacía
                hand_raw = self._empty_hand_res
            hands = self._hand_tracker.stabilize(
                hand_raw,
                ts_s,
                pose_detected,
                self._raw_image,  # Sin suavizar, igual que las manos: ambas van al mismo tiempo.
                self._visibility,
                image_aspect,
            )
        elif self._hand_tracker is not None:
            hands = self._hand_tracker.reset()
        else:
            hands = self._empty_hands
        self._track_hands_next = should_hands
        if search_due:
            self._note_search(pose_res, raw_face, hand_run, ts_s)

        # Pose deja los brazos descruzados al taparse; las manos detectadas fijan dónde terminan.
        arms = self._arm_fusion.update(
            ts_s, pose_detected, smooth_world, smooth_image, self._visibility, hands, image_aspect
        )

        if self._face_tracker is not None and raw_face is not None:
            occ = self._occlusion.update(
                timestamp_s=ts_s,
                face_detected=raw_face.detected,
                face_image=raw_face.raw_image,
                pose_detected=pose_detected,
                pose_image=smooth_image,
                pose_visibility=self._visibility,
                left_hand_detected=hands.left_detected,
                left_hand_image=hands.left_image,
                right_hand_detected=hands.right_detected,
                right_hand_image=hands.right_image,
            )
            face = self._face_tracker.stabilize(raw_face, ts_s, occ)
        else:
            occ = OcclusionState(False, False)
            face = self._empty_face

        mic_val = float(np.clip(mic_mouth_open, 0.0, 1.0))
        # Labios + `jawOpen` (`tracking/mouth.py`): ve la boca abierta aunque la cabeza se incline.
        vis_mouth = openness_from_lips(face.lips_gap, face.blendshapes) if face.detected else 0.0
        if occ.hand_over_mouth:
            effective_mouth = mic_val
        elif face.detected:
            effective_mouth = float(np.clip(max(vis_mouth, mic_val * 0.85), 0.0, 1.0))
        else:
            effective_mouth = mic_val

        return TrackingFrame(
            timestamp_s=ts_s,
            pose_detected=pose_detected,
            face_detected=face.detected,
            left_hand_detected=hands.left_detected,
            right_hand_detected=hands.right_detected,
            pose_world=arms.world,
            pose_image=arms.image,
            pose_visibility=arms.visibility,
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
            hand_over_face=occ.hand_over_face,
            hand_over_mouth=occ.hand_over_mouth,
            face_pose_confidence=face.pose_confidence,
            image_aspect=image_aspect,
            face_mouth_open=vis_mouth,
        )

    def calibrate_neutral(self) -> None:
        """Calibra la postura neutra de hombros y filtros en el analizador."""
        self._posture.calibrate_shoulders()

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._pose_detector.close()
        if self._hand_tracker is not None:
            self._hand_tracker.close()
        if self._face_tracker is not None:
            self._face_tracker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
