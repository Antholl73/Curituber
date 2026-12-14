"""Pruebas de la vuelta del avatar para el menú: pose A, cámara, recorte y render sin ventana."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from curituber.assets.mannequin import build_mannequin_glb
from curituber.core.math3d import quat_identity, quat_rotate_vec
from curituber.core.types import AvatarPose
from curituber.render.glb_loader import load_glb_avatar
from curituber.render.turntable import (
    a_pose,
    crop_to_content,
    fit_camera,
    posed_positions,
    render_turntable,
    spin_matrix,
    turntable_angles,
)


def _t_pose() -> AvatarPose:
    """La misma pose sin giros: el avatar se queda en su pose T de reposo."""
    return replace(a_pose(), local_rotations={})


def _hand_vertices(asset, bone: str) -> np.ndarray:
    idx = asset.canonical_names.index(bone)
    return (asset.joints[:, 0] == idx) & (asset.weights[:, 0] > 0.5)


def test_a_pose_lowers_each_upper_arm_45_degrees_from_t_pose() -> None:
    pose = a_pose()
    left = quat_rotate_vec(pose.local_rotations["leftUpperArm"], np.array([1.0, 0.0, 0.0]))
    right = quat_rotate_vec(pose.local_rotations["rightUpperArm"], np.array([-1.0, 0.0, 0.0]))
    s = math.sqrt(0.5)
    np.testing.assert_allclose(left, [s, -s, 0.0], atol=1e-5)
    np.testing.assert_allclose(right, [-s, -s, 0.0], atol=1e-5)
    # Todo lo demás queda quieto y la cara neutra.
    rest = {k: v for k, v in pose.local_rotations.items() if not k.endswith("UpperArm")}
    assert all(np.allclose(q, quat_identity()) for q in rest.values())
    assert pose.mouth_open == pose.blink_left == pose.blink_right == 0.0


def test_a_pose_brings_the_mannequin_hands_down_and_in(tmp_path: Path) -> None:
    asset = load_glb_avatar(build_mannequin_glb(tmp_path / "m.glb"))
    t_pts, a_pts = posed_positions(asset, _t_pose()), posed_positions(asset, a_pose())
    np.testing.assert_allclose(t_pts, asset.positions, atol=1e-4)  # Sin giros = reposo
    for bone, side in (("leftHand", 1.0), ("rightHand", -1.0)):
        hand = _hand_vertices(asset, bone)
        assert hand.any()
        drop = t_pts[hand, 1].mean() - a_pts[hand, 1].mean()
        assert drop > 0.2  # Las manos bajan (brazos de ~0,55 m a 45°: ~0,4 m)
        assert side * a_pts[hand, 0].mean() < side * t_pts[hand, 0].mean()  # Y se acercan
    legs = _hand_vertices(asset, "leftUpperLeg")
    np.testing.assert_allclose(a_pts[legs], t_pts[legs], atol=1e-5)


def test_turntable_angles_cover_one_full_turn_without_repeating() -> None:
    angles = turntable_angles(36)
    assert len(angles) == 36
    assert angles[0] == 0.0
    np.testing.assert_allclose(np.degrees(np.diff(angles)), 10.0, atol=1e-4)
    assert np.degrees(angles[-1]) == pytest.approx(350.0, abs=1e-3)


def test_spin_matrix_turns_around_the_vertical_axis_through_the_center() -> None:
    center = np.array([0.3, 1.0, -0.2], dtype=np.float32)
    half = spin_matrix(center, math.pi)
    on_axis = half @ np.array([0.3, 5.0, -0.2, 1.0])
    np.testing.assert_allclose(on_axis, [0.3, 5.0, -0.2, 1.0], atol=1e-5)
    moved = half @ np.array([0.5, 1.2, 0.1, 1.0])  # Media vuelta: espejo en X y Z, Y igual
    np.testing.assert_allclose(moved, [0.1, 1.2, -0.5, 1.0], atol=1e-5)


def test_fit_camera_keeps_every_angle_of_the_turn_in_view() -> None:
    rng = np.random.default_rng(3)
    pts = rng.uniform([-0.8, 0.0, -0.2], [0.6, 1.7, 0.3], size=(400, 3)).astype(np.float32)
    view, proj, center, size = fit_camera(pts, 200)
    assert size[1] == 200 and 8 <= size[0] <= 200
    homo = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    for angle in turntable_angles(12):
        clip = (proj @ view @ spin_matrix(center, float(angle)) @ homo.T).T
        assert np.all(np.abs(clip[:, :3] / clip[:, 3:]) <= 1.0)


def test_crop_to_content_keeps_the_union_of_all_frames() -> None:
    a = np.zeros((10, 12, 4), dtype=np.uint8)
    b = np.zeros_like(a)
    a[2:4, 3:5, 3] = 255
    b[6:8, 8:10, 3] = 255
    out = crop_to_content([a, b])
    assert [f.shape for f in out] == [(6, 7, 4), (6, 7, 4)]
    assert out[0][0, 0, 3] == 255 and out[1][-1, -1, 3] == 255
    with pytest.raises(ValueError):
        crop_to_content([np.zeros_like(a)])


def _egl_available() -> bool:
    import moderngl

    try:
        moderngl.create_standalone_context(backend="egl").release()
    except Exception:  # noqa: BLE001
        return False
    return True


def test_render_turntable_spins_the_mannequin_offscreen(tmp_path: Path) -> None:
    if not _egl_available():
        pytest.skip("Contexto EGL headless no disponible en este entorno")
    glb = build_mannequin_glb(tmp_path / "m.glb")
    frames = render_turntable(glb, frames=8, height=96, supersample=1)
    assert len(frames) == 8
    assert len({f.shape for f in frames}) == 1 and frames[0].shape[0] <= 96
    solid = [f[..., 3] > 0 for f in frames]
    assert all(s.mean() > 0.05 for s in solid)
    assert not np.array_equal(frames[0], frames[2])  # Gira: de frente no es igual que de lado
    # Media vuelta sobre su eje: la silueta de espaldas es la de frente en espejo.
    front, back = solid[0], np.fliplr(solid[4])
    iou = (front & back).sum() / (front | back).sum()
    assert iou > 0.9


def test_spin_worker_fills_the_cache_for_the_menu(tmp_path: Path) -> None:
    if not _egl_available():
        pytest.skip("Contexto EGL headless no disponible en este entorno")
    from curituber.app._spin_worker import main
    from curituber.app.spin_cache import SpinJob, spin_cache_path

    glb = build_mannequin_glb(tmp_path / "m.glb")
    out = spin_cache_path(glb, tmp_path)
    assert main([str(glb), "--out", str(out), "--height", "64"]) == 0
    job = SpinJob(glb, tmp_path)  # Ya está en caché: no lanza otro render
    frames = job.frames()
    assert frames is not None and len(frames) == 36
    assert frames[0].shape[0] <= 64 and all(f.shape == frames[0].shape for f in frames)
