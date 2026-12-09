"""Pruebas unitarias para postura (cuerpo completo vs. solo torso) y métricas de cadera."""

from __future__ import annotations

import math
import numpy as np

from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
)
from curituber.core.types import PostureMode
from curituber.tracking.posture import (
    PostureAnalyzer,
    PostureConfig,
    compute_hip_metrics,
    estimate_torso_yaw_deg,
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


def test_torso_yaw_estimation() -> None:
    for expected in (0.0, 45.0, -60.0, 135.0):
        world, _, _ = _make_pose(yaw_deg=expected)
        got = estimate_torso_yaw_deg(world)
        assert math.isclose(got, expected, abs_tol=1e-3)


def test_posture_analyzer_hysteresis_seated_to_full_body() -> None:
    cfg = PostureConfig(enter_full_body_frames=3, exit_full_body_frames=3, blend_speed=10.0)
    analyzer = PostureAnalyzer(cfg)

    w, im, v = _make_pose(lower_visible=False)
    st = analyzer.update(True, w, im, v, 0.0)
    assert st.mode == PostureMode.UPPER_BODY
    assert st.lower_body_blend == 0.0

    w, im, v = _make_pose(lower_visible=True, lower_in_frame=True)
    st1 = analyzer.update(True, w, im, v, 0.033)
    st2 = analyzer.update(True, w, im, v, 0.066)
    assert st1.mode == PostureMode.UPPER_BODY
    assert st2.mode == PostureMode.UPPER_BODY

    st3 = analyzer.update(True, w, im, v, 0.100)
    assert st3.mode == PostureMode.FULL_BODY
    assert st3.lower_body_blend > 0.0

    w, im, v = _make_pose(lower_visible=True, lower_in_frame=False)
    for idx in range(4):
        st_exit = analyzer.update(True, w, im, v, 0.133 + idx * 0.033)
    assert st_exit.mode == PostureMode.UPPER_BODY


def test_posture_allows_single_ankle_while_dancing() -> None:
    cfg = PostureConfig(enter_full_body_frames=2, exit_full_body_frames=3)
    analyzer = PostureAnalyzer(cfg)
    w, im, v = _make_pose(lower_visible=True, lower_in_frame=True)
    v[RIGHT_ANKLE] = 0.1

    analyzer.update(True, w, im, v, 0.0)
    st = analyzer.update(True, w, im, v, 0.033)
    assert st.mode == PostureMode.FULL_BODY


def test_hip_metrics_roll_sway_and_twist() -> None:
    world, image, vis = _make_pose(yaw_deg=0.0)
    image[LEFT_HIP, 0] = 0.65
    image[RIGHT_HIP, 0] = 0.55
    image[LEFT_SHOULDER, 0] = 0.55
    image[RIGHT_SHOULDER, 0] = 0.45
    world[RIGHT_HIP, 1] += 0.08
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
