"""Pruebas para el overlay de diagnóstico 2D."""

from __future__ import annotations

import numpy as np

from curituber.core.topology import BLENDSHAPE_KEYS, FACE_LANDMARK_COUNT
from curituber.core.types import CalibrationState, PostureMode, PostureState, TrackingFrame
from curituber.render.overlay import draw_tracking_overlay


def test_draw_tracking_overlay_renders_all_layers() -> None:
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    tf = TrackingFrame(
        timestamp_s=0.0,
        pose_detected=True,
        face_detected=True,
        left_hand_detected=True,
        right_hand_detected=True,
        pose_world=np.zeros((33, 3), dtype=np.float32),
        pose_image=np.full((33, 2), 0.5, dtype=np.float32),
        pose_visibility=np.ones((33,), dtype=np.float32),
        left_hand_world=np.zeros((21, 3), dtype=np.float32),
        left_hand_image=np.full((21, 2), 0.4, dtype=np.float32),
        right_hand_world=np.zeros((21, 3), dtype=np.float32),
        right_hand_image=np.full((21, 2), 0.6, dtype=np.float32),
        left_hand_openness=0.8,
        right_hand_openness=0.2,
        face_image=np.full((FACE_LANDMARK_COUNT, 2), 0.5, dtype=np.float32),
        face_blendshapes={k: 0.1 for k in BLENDSHAPE_KEYS},
        mic_mouth_open=0.4,
        mouth_open_effective=0.4,
        head_rotation_matrix=np.eye(3, dtype=np.float32),
        head_euler_deg=np.array([1.0, -2.0, 0.5], dtype=np.float32),
        gaze_xy=(0.1, -0.1),
        posture=PostureState(
            PostureMode.UPPER_BODY, 0.0, 0.0, 0.0, 5.0, -4.0, 0.2, (0.5, 0.7), True, 0.9, 0.0
        ),
    )
    draw_tracking_overlay(canvas, tf, 30.0, 310.0, calibration=CalibrationState(), mic_active=True)
    assert int(np.count_nonzero(canvas)) > 0
