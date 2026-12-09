"""Pruebas de manos, expresiones faciales y pipeline integrado de tracking."""

from __future__ import annotations

from types import SimpleNamespace
import math
import numpy as np

from curituber.core.topology import (
    BLENDSHAPE_KEYS,
    FACE_LANDMARK_COUNT,
    LEFT_WRIST,
    RIGHT_WRIST,
)
from curituber.core.types import PostureMode
from curituber.tracking.face import estimate_gaze_xy, rotation_matrix_to_euler_deg
from curituber.tracking.hands import assign_detected_hands, estimate_hand_openness
from curituber.tracking.pipeline import BodyFaceTracker


def test_hand_openness_and_wrist_assignment() -> None:
    open_hand = np.zeros((21, 3), dtype=np.float32)
    open_hand[9] = [0.0, -0.1, 0.0]
    for tip in (4, 8, 12, 16, 20):
        open_hand[tip] = [0.0, -0.2, 0.0]
    assert estimate_hand_openness(open_hand) > 0.85

    fist = np.zeros((21, 3), dtype=np.float32)
    fist[9] = [0.0, -0.1, 0.0]
    for tip in (4, 8, 12, 16, 20):
        fist[tip] = [0.0, -0.09, 0.0]
    assert estimate_hand_openness(fist) < 0.1

    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.zeros((33,), dtype=np.float32)
    pose_img[LEFT_WRIST] = [0.8, 0.5]
    pose_img[RIGHT_WRIST] = [0.2, 0.5]
    pose_vis[LEFT_WRIST] = 0.9
    pose_vis[RIGHT_WRIST] = 0.9

    fake_res = SimpleNamespace(
        hand_landmarks=[
            [SimpleNamespace(x=0.21, y=0.51)],
            [SimpleNamespace(x=0.79, y=0.49)],
        ],
        handedness=[[], []],
    )
    l_idx, r_idx = assign_detected_hands(fake_res, True, pose_img, pose_vis)
    assert l_idx == 1
    assert r_idx == 0


def test_face_euler_and_gaze_helpers() -> None:
    assert len(BLENDSHAPE_KEYS) == 51
    assert "mouthFunnel" in BLENDSHAPE_KEYS
    assert "mouthPucker" in BLENDSHAPE_KEYS

    eye_rot = np.eye(3, dtype=np.float32)
    assert np.allclose(rotation_matrix_to_euler_deg(eye_rot), [0.0, 0.0, 0.0], atol=1e-4)

    ang = math.radians(30.0)
    rot_y = np.array(
        [
            [math.cos(ang), 0.0, math.sin(ang)],
            [0.0, 1.0, 0.0],
            [-math.sin(ang), 0.0, math.cos(ang)],
        ],
        dtype=np.float32,
    )
    euler = rotation_matrix_to_euler_deg(rot_y)
    assert math.isclose(float(euler[1]), 30.0, abs_tol=1e-2)

    gx, gy = estimate_gaze_xy(
        {
            "eyeLookOutLeft": 0.0,
            "eyeLookInLeft": 0.8,
            "eyeLookInRight": 0.0,
            "eyeLookOutRight": 0.8,
            "eyeLookUpLeft": 0.6,
            "eyeLookUpRight": 0.6,
            "eyeLookDownLeft": 0.0,
            "eyeLookDownRight": 0.0,
        }
    )
    assert gx < -0.7
    assert gy > 0.5


def test_tracker_smoke_on_blank_frame() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    with BodyFaceTracker(
        pose_variant="lite",
        enable_face=True,
        hands_mode="always",
        auto_download=False,
    ) as tracker:
        res = tracker.process_rgb(frame, timestamp_s=0.1, mic_mouth_open=0.65)
        assert res.pose_world.shape == (33, 3)
        assert res.pose_image.shape == (33, 2)
        assert res.pose_visibility.shape == (33,)
        assert res.left_hand_world.shape == (21, 3)
        assert res.right_hand_image.shape == (21, 2)
        assert res.face_image.shape == (FACE_LANDMARK_COUNT, 2)
        assert res.head_euler_deg.shape == (3,)
        assert len(res.face_blendshapes) == 51
        assert res.pose_detected is False
        assert res.face_detected is False
        assert res.left_hand_detected is False
        assert res.right_hand_detected is False
        assert res.posture.mode == PostureMode.NONE
        assert math.isclose(res.mic_mouth_open, 0.65, abs_tol=1e-4)
        assert math.isclose(res.mouth_open_effective, 0.65, abs_tol=1e-4)
