"""Pruebas para el maniquí .glb, cargador pygltflib y skinning en matriz."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from curituber.assets.mannequin import build_mannequin_glb
from curituber.core.math3d import quat_from_axis_angle, quat_identity
from curituber.core.types import AvatarPose
from curituber.render.avatar_scene import MAX_JOINTS, compute_skin_matrices
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.skeleton import CANONICAL_BONES


def test_mannequin_glb_roundtrip_and_rest_skinning(tmp_path: Path) -> None:
    glb_path = tmp_path / "mannequin_test.glb"
    build_mannequin_glb(glb_path)
    assert glb_path.exists()

    asset = load_glb_avatar(glb_path)
    assert len(asset.joint_names) == len(CANONICAL_BONES)
    assert set(asset.canonical_names) == set(CANONICAL_BONES)
    assert np.all(asset.joints < len(asset.joint_names))
    assert np.allclose(np.sum(asset.weights, axis=1), 1.0, atol=1e-5)

    # En pose de reposo, todas las matrices de skinning deben ser identidad 4x4
    idle_pose = AvatarPose(
        root_translation=np.zeros((3,), dtype=np.float32),
        local_rotations={name: quat_identity() for name in CANONICAL_BONES},
        mouth_open=0.0,
        smile=0.0,
        blink_left=0.0,
        blink_right=0.0,
        gaze_xy=(0.0, 0.0),
        left_hand_openness=1.0,
        right_hand_openness=1.0,
        lower_body_blend=0.0,
    )
    skin_mats = np.zeros((MAX_JOINTS, 4, 4), dtype=np.float32)
    compute_skin_matrices(asset, idle_pose, skin_mats)
    for j in range(len(asset.joint_names)):
        assert np.allclose(skin_mats[j], np.eye(4, dtype=np.float32), atol=1e-5)


def test_skin_matrices_apply_root_rotation_and_blink(tmp_path: Path) -> None:
    glb_path = tmp_path / "mannequin_test.glb"
    build_mannequin_glb(glb_path)
    asset = load_glb_avatar(glb_path)

    rots = {name: quat_identity() for name in CANONICAL_BONES}
    rots["hips"] = quat_from_axis_angle(
        np.array([0.0, 1.0, 0.0], dtype=np.float32), math.radians(90.0)
    )
    pose = AvatarPose(
        root_translation=np.array([0.2, 0.0, 0.0], dtype=np.float32),
        local_rotations=rots,
        mouth_open=0.8,
        smile=0.0,
        blink_left=1.0,
        blink_right=0.0,
        gaze_xy=(0.0, 0.0),
        left_hand_openness=1.0,
        right_hand_openness=1.0,
        lower_body_blend=0.0,
    )
    skin_mats = np.zeros((MAX_JOINTS, 4, 4), dtype=np.float32)
    compute_skin_matrices(asset, pose, skin_mats)

    eye_l_idx = asset.joint_names.index("eyeL")
    # Recordar que out_mats está transpuesto (column-major para OpenGL): escala Y en [1, 1]
    assert abs(float(skin_mats[eye_l_idx, 1, 1])) < 0.25
    assert not np.allclose(skin_mats[0], np.eye(4, dtype=np.float32), atol=1e-2)


def test_offscreen_moderngl_skinning_render(tmp_path: Path) -> None:
    import moderngl
    import pytest

    from curituber.render.avatar_scene import SkinnedAvatarRenderer

    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception:  # noqa: BLE001 - sin contexto EGL la prueba se omite
        pytest.skip("Contexto EGL headless no disponible en este entorno")

    glb_path = tmp_path / "mannequin_gpu.glb"
    build_mannequin_glb(glb_path)
    asset = load_glb_avatar(glb_path)
    renderer = SkinnedAvatarRenderer(ctx, asset)
    fbo = ctx.simple_framebuffer((160, 120), components=4)
    try:
        fbo.use()
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        pose = AvatarPose(
            root_translation=np.zeros((3,), dtype=np.float32),
            local_rotations={name: quat_identity() for name in CANONICAL_BONES},
            mouth_open=0.2,
            smile=0.0,
            blink_left=0.0,
            blink_right=0.0,
            gaze_xy=(0.0, 0.0),
            left_hand_openness=1.0,
            right_hand_openness=1.0,
            lower_body_blend=1.0,
        )
        renderer.render(pose, 160.0 / 120.0)
        rgba = np.frombuffer(fbo.read(components=4), dtype=np.uint8).reshape(120, 160, 4)
        assert int(np.count_nonzero(rgba[:, :, 3] > 200)) > 500
        assert int(np.count_nonzero(rgba[:, :, 3] == 0)) > 5000
    finally:
        renderer.release()
        fbo.release()
        ctx.release()
