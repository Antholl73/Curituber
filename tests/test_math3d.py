"""Pruebas unitarias para álgebra 3D (cuaterniones y matrices)."""

from __future__ import annotations

import math

import numpy as np

from curituber.core.math3d import (
    look_at_mat4,
    mat4_trs,
    perspective_mat4,
    quat_from_axis_angle,
    quat_from_two_vectors,
    quat_identity,
    quat_rotate_vec,
    quat_slerp,
)


def test_quat_from_two_vectors_aligns_and_handles_opposite() -> None:
    u = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    q = quat_from_two_vectors(u, v)
    assert np.allclose(quat_rotate_vec(q, u), v, atol=1e-5)

    # Caso antiparalelo 180°
    q_opp = quat_from_two_vectors(u, -u)
    assert np.allclose(quat_rotate_vec(q_opp, u), -u, atol=1e-5)


def test_quat_slerp_takes_shortest_path() -> None:
    q0 = quat_identity()
    q1 = quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), math.radians(90.0))
    q_mid = quat_slerp(q0, -q1, 0.5)  # Signo invertido equivalente
    rotated = quat_rotate_vec(q_mid, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    expected = np.array(
        [math.cos(math.radians(45.0)), 0.0, -math.sin(math.radians(45.0))], dtype=np.float32
    )
    assert np.allclose(rotated, expected, atol=1e-5)


def test_mat4_trs_and_camera_matrices() -> None:
    q = quat_from_axis_angle(np.array([0.0, 0.0, 1.0], dtype=np.float32), math.radians(90.0))
    m = mat4_trs(translation=np.array([1.0, 2.0, 3.0], dtype=np.float32), quat=q)
    pt = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    out = m @ pt
    assert np.allclose(out[:3], [1.0, 3.0, 3.0], atol=1e-5)

    view = look_at_mat4(
        np.array([0.0, 1.0, 2.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    proj = perspective_mat4(45.0, 16.0 / 9.0, 0.1, 20.0)
    assert view.shape == (4, 4)
    assert proj.shape == (4, 4)
    assert np.all(np.isfinite(proj @ view))
