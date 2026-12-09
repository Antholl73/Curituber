"""Submódulo de seguimiento de manos 3D y emparejamiento con muñecas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from curituber.core.filters import VectorOneEuroFilter
from curituber.core.topology import (
    FINGERTIP_INDICES,
    HAND_LANDMARK_COUNT,
    LEFT_WRIST,
    RIGHT_WRIST,
)


def estimate_hand_openness(hand_world: np.ndarray) -> float:
    """Calcula apertura aproximada de la mano en [0, 1] usando escala de palma y puntas."""
    wrist = hand_world[0]
    palm_size = float(np.linalg.norm(hand_world[9] - wrist))
    if palm_size < 1e-4:
        return 0.0

    tip_dists = [float(np.linalg.norm(hand_world[idx] - wrist)) for idx in FINGERTIP_INDICES]
    ratio = (sum(tip_dists) / len(tip_dists)) / palm_size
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


@dataclass
class HandsOutput:
    """Resultado suavizado de ambas manos."""

    left_detected: bool
    right_detected: bool
    left_world: np.ndarray
    left_image: np.ndarray
    right_world: np.ndarray
    right_image: np.ndarray
    left_openness: float
    right_openness: float


class _HandSlot:
    """Buffers y filtros reutilizables para una sola mano (izquierda o derecha)."""

    def __init__(self) -> None:
        self._world_filter = VectorOneEuroFilter(
            (HAND_LANDMARK_COUNT, 3), min_cutoff=1.8, beta=0.08
        )
        self._image_filter = VectorOneEuroFilter(
            (HAND_LANDMARK_COUNT, 2), min_cutoff=2.2, beta=0.35
        )
        self.raw_world = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
        self.raw_image = np.zeros((HAND_LANDMARK_COUNT, 2), dtype=np.float32)

    def reset(self) -> tuple[bool, np.ndarray, np.ndarray, float]:
        self._world_filter.reset()
        self._image_filter.reset()
        return False, self.raw_world, self.raw_image, 0.0

    def update(
        self,
        hand_result: mp_vision.HandLandmarkerResult,
        idx: int | None,
        ts_s: float,
    ) -> tuple[bool, np.ndarray, np.ndarray, float]:
        if idx is None:
            return self.reset()

        img_lms = hand_result.hand_landmarks[idx]
        has_world = idx < len(hand_result.hand_world_landmarks)
        wld_lms = hand_result.hand_world_landmarks[idx] if has_world else img_lms
        for j in range(HAND_LANDMARK_COUNT):
            wl = wld_lms[j]
            il = img_lms[j]
            self.raw_world[j, 0] = wl.x
            self.raw_world[j, 1] = wl.y
            self.raw_world[j, 2] = wl.z
            self.raw_image[j, 0] = il.x
            self.raw_image[j, 1] = il.y

        smooth_world = self._world_filter(self.raw_world, ts_s)
        smooth_image = self._image_filter(self.raw_image, ts_s)
        return True, smooth_world, smooth_image, estimate_hand_openness(smooth_world)


class HandTracker:
    """Envuelve MediaPipe HandLandmarker con emparejamiento de muñeca y suavizado."""

    def __init__(self, model_path: Path) -> None:
        opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(opts)
        self._left = _HandSlot()
        self._right = _HandSlot()

    def reset(self) -> HandsOutput:
        l_det, l_w, l_i, l_o = self._left.reset()
        r_det, r_w, r_i, r_o = self._right.reset()
        return HandsOutput(l_det, r_det, l_w, l_i, r_w, r_i, l_o, r_o)

    def detect(
        self,
        mp_image: mp.Image,
        ts_ms: int,
        ts_s: float,
        pose_detected: bool,
        pose_image: np.ndarray,
        pose_visibility: np.ndarray,
    ) -> HandsOutput:
        res = self._detector.detect_for_video(mp_image, ts_ms)
        left_idx, right_idx = assign_detected_hands(res, pose_detected, pose_image, pose_visibility)
        l_det, l_w, l_i, l_o = self._left.update(res, left_idx, ts_s)
        r_det, r_w, r_i, r_o = self._right.update(res, right_idx, ts_s)
        return HandsOutput(l_det, r_det, l_w, l_i, r_w, r_i, l_o, r_o)

    def close(self) -> None:
        self._detector.close()
