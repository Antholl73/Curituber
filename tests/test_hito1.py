"""Pruebas unitarias e integración ligera para el Hito 1."""

from __future__ import annotations

from types import SimpleNamespace
import math
import numpy as np
import pytest

from curituber.audio import compute_speech_openness
from curituber.filters import OneEuroFilter, VectorOneEuroFilter
from curituber.posture import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PostureAnalyzer,
    PostureConfig,
    PostureMode,
    compute_hip_metrics,
    estimate_torso_yaw_deg,
)
from curituber.tracker import (
    BLENDSHAPE_KEYS,
    FACE_LANDMARK_COUNT,
    BodyFaceTracker,
    assign_detected_hands,
    estimate_gaze_xy,
    estimate_hand_openness,
    rotation_matrix_to_euler_deg,
)


def _make_pose(
    *,
    yaw_deg: float = 0.0,
    lower_visible: bool = True,
    lower_in_frame: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    world = np.zeros((33, 3), dtype=np.float32)
    image = np.full((33, 2), 0.5, dtype=np.float32)
    vis = np.full((33,), 0.95, dtype=np.float32)

    rad = math.radians(yaw_deg)
    # Vector LR de hombro izquierdo -> derecho (en frente apunta hacia -X)
    dx = -math.cos(rad) * 0.2
    dz = math.sin(rad) * 0.2

    world[LEFT_SHOULDER] = [-dx, -0.4, -dz]
    world[RIGHT_SHOULDER] = [dx, -0.4, dz]
    world[LEFT_HIP] = [-dx * 0.7, 0.0, -dz * 0.7]
    world[RIGHT_HIP] = [dx * 0.7, 0.0, dz * 0.7]

    if not lower_visible:
        vis[[LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE]] = 0.1
    if not lower_in_frame:
        image[[LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE], 1] = 1.05
    else:
        image[[LEFT_KNEE, RIGHT_KNEE], 1] = 0.72
        image[[LEFT_ANKLE, RIGHT_ANKLE], 1] = 0.90

    return world, image, vis


def test_one_euro_filter_reduces_jitter_and_handles_dt_zero() -> None:
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    assert flt(0.0, 0.0) == 0.0
    assert flt(10.0, 0.0) == 0.0  # dt=0 ignora actualización sin NaN

    outputs = [flt(1.0 + (0.2 if i % 2 == 0 else -0.2), i * 0.033) for i in range(1, 30)]
    assert np.std(outputs[10:]) < 0.12


def test_vector_one_euro_filter_shape_and_tracking() -> None:
    flt = VectorOneEuroFilter((33, 3), min_cutoff=1.2, beta=0.03)
    arr = np.ones((33, 3), dtype=np.float32)
    out0 = flt(arr, 0.0)
    assert out0.shape == (33, 3)
    assert np.allclose(out0, 1.0)

    target = np.full((33, 3), 2.0, dtype=np.float32)
    for i in range(1, 20):
        out = flt(target, i * 0.033)
    assert np.allclose(out, 2.0, atol=0.05)

    with pytest.raises(ValueError):
        flt(np.zeros((10, 3), dtype=np.float32), 1.0)


def test_torso_yaw_estimation() -> None:
    for expected in (0.0, 45.0, -60.0, 135.0):
        world, _, _ = _make_pose(yaw_deg=expected)
        got = estimate_torso_yaw_deg(world)
        assert math.isclose(got, expected, abs_tol=1e-3)


def test_posture_analyzer_hysteresis_seated_to_full_body() -> None:
    cfg = PostureConfig(enter_full_body_frames=3, exit_full_body_frames=3, blend_speed=10.0)
    analyzer = PostureAnalyzer(cfg)

    # Sentado / solo torso
    w, im, v = _make_pose(lower_visible=False)
    st = analyzer.update(True, w, im, v, 0.0)
    assert st.mode == PostureMode.UPPER_BODY
    assert st.lower_body_blend == 0.0

    # Aparecen piernas: requiere 3 frames consecutivos por histéresis
    w, im, v = _make_pose(lower_visible=True, lower_in_frame=True)
    st1 = analyzer.update(True, w, im, v, 0.033)
    st2 = analyzer.update(True, w, im, v, 0.066)
    assert st1.mode == PostureMode.UPPER_BODY
    assert st2.mode == PostureMode.UPPER_BODY

    st3 = analyzer.update(True, w, im, v, 0.100)
    assert st3.mode == PostureMode.FULL_BODY
    assert st3.lower_body_blend > 0.0

    # Desaparecen piernas fuera de cuadro: vuelve suavemente a UPPER_BODY
    w, im, v = _make_pose(lower_visible=True, lower_in_frame=False)
    for idx in range(4):
        st_exit = analyzer.update(True, w, im, v, 0.133 + idx * 0.033)
    assert st_exit.mode == PostureMode.UPPER_BODY


def test_posture_allows_single_ankle_while_dancing() -> None:
    cfg = PostureConfig(enter_full_body_frames=2, exit_full_body_frames=3)
    analyzer = PostureAnalyzer(cfg)
    w, im, v = _make_pose(lower_visible=True, lower_in_frame=True)
    v[RIGHT_ANKLE] = 0.1  # Un pie temporalmente tapado al cruzar piernas

    analyzer.update(True, w, im, v, 0.0)
    st = analyzer.update(True, w, im, v, 0.033)
    assert st.mode == PostureMode.FULL_BODY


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
            [SimpleNamespace(x=0.21, y=0.51)],  # más cerca de RIGHT_WRIST
            [SimpleNamespace(x=0.79, y=0.49)],  # más cerca de LEFT_WRIST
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


def test_hip_metrics_roll_sway_and_twist() -> None:
    world, image, vis = _make_pose(yaw_deg=0.0)
    # Cadera desplazada a la derecha en imagen y bajada en lado derecho
    image[LEFT_HIP, 0] = 0.65
    image[RIGHT_HIP, 0] = 0.55
    image[LEFT_SHOULDER, 0] = 0.55
    image[RIGHT_SHOULDER, 0] = 0.45
    world[RIGHT_HIP, 1] += 0.08
    # Hombros girados +30 grados respecto a cadera
    rad = math.radians(30.0)
    world[LEFT_SHOULDER] = [math.cos(rad) * 0.2, -0.4, -math.sin(rad) * 0.2]
    world[RIGHT_SHOULDER] = [-math.cos(rad) * 0.2, -0.4, math.sin(rad) * 0.2]

    hips_ok, hip_yaw, hip_roll, twist, sway, hip_xy = compute_hip_metrics(world, image, vis)
    assert hips_ok is True
    assert math.isclose(hip_yaw, 0.0, abs_tol=1e-3)
    assert hip_roll > 15.0
    assert math.isclose(twist, 30.0, abs_tol=1.0)
    assert sway > 0.5
    assert math.isclose(hip_xy[0], 0.60, abs_tol=1e-3)


def test_speech_openness_gate_and_vowels() -> None:
    silence = np.full((1024,), 0.001, dtype=np.float32)
    _, open_sil, active_sil = compute_speech_openness(silence, noise_floor=0.008)
    assert open_sil == 0.0
    assert active_sil is False

    t = np.arange(1024, dtype=np.float32) / 48000.0
    vowel = (0.12 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    _, open_vox, active_vox = compute_speech_openness(vowel, noise_floor=0.008, gain=1.0)
    assert active_vox is True
    assert 0.3 <= open_vox <= 1.0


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
