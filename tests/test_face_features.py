"""Pruebas unitarias para detección y animación GPU de boca (Hito 4)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from curituber.app.points_model import PointsModel
from curituber.avatar.character import build_rigged_character_mesh
from curituber.avatar.face_features import detect_face_features
from curituber.avatar.glb_writer import write_rigged_glb
from curituber.avatar.landmarks import infer_character_layout
from curituber.avatar.pose_points import face_points_in_crop, load_points, save_points
from curituber.core.math3d import quat_from_axis_angle, quat_identity
from curituber.core.topology import (
    LEFT_EYE,
    LEFT_SHOULDER,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_EYE,
    RIGHT_SHOULDER,
)
from curituber.core.types import AvatarPose
from curituber.render.avatar_scene import MAX_JOINTS, compute_skin_matrices
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.skeleton import CANONICAL_BONES


def _draw_character(
    *,
    mouth: bool = True,
    face_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dibuja un personaje frontal sintético controlando presencia de boca y mascarilla."""
    w, h = 320, 420
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    # Cabello y rostro
    d.ellipse([112, 24, 208, 128], fill=(42, 32, 38, 255))
    d.ellipse([124, 44, 196, 124], fill=(238, 205, 185, 255))
    # Cuello, torso y brazos
    d.rectangle([148, 122, 172, 144], fill=(230, 194, 172, 255))
    d.rectangle([114, 140, 206, 260], fill=(60, 120, 195, 255))
    d.rectangle([78, 144, 114, 248], fill=(60, 120, 195, 255))
    d.rectangle([206, 144, 242, 248], fill=(60, 120, 195, 255))
    d.rectangle([120, 260, 152, 396], fill=(45, 55, 80, 255))
    d.rectangle([168, 260, 200, 396], fill=(45, 55, 80, 255))

    # Ojos estáticos de referencia
    for ex in (144, 176):
        d.ellipse([ex - 8, 70, ex + 8, 82], fill=(252, 252, 252, 255))
        d.ellipse([ex - 3, 72, ex + 4, 80], fill=(25, 55, 170, 255))
        d.ellipse([ex - 1, 74, ex + 2, 78], fill=(12, 12, 15, 255))

    if face_mask:
        d.rectangle([126, 88, 194, 124], fill=(32, 36, 44, 255))
    elif mouth:
        d.rounded_rectangle([148, 100, 172, 108], radius=3, fill=(195, 48, 56, 255))
        d.line([(149, 104), (171, 104)], fill=(95, 18, 24, 255), width=2)

    rgba = np.asarray(im, dtype=np.uint8)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    pose = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose[NOSE] = (160 / w, 90 / h, 0.9)
    pose[LEFT_EYE] = (176 / w, 76 / h, 0.9)
    pose[RIGHT_EYE] = (144 / w, 76 / h, 0.9)
    pose[LEFT_SHOULDER] = (198 / w, 148 / h, 0.9)
    pose[RIGHT_SHOULDER] = (122 / w, 148 / h, 0.9)
    return rgba[:, :, :3], alpha, pose


def test_detects_mouth_presence_and_position() -> None:
    rgb, alpha, pose = _draw_character(mouth=True)
    layout = infer_character_layout(alpha, pose)
    feats = detect_face_features(rgb, alpha, layout, pose_keypoints=pose)

    assert feats.has_mouth is True
    assert feats.mouth.present is True
    assert feats.mouth.center_uv[1] == pytest.approx(104 / 420, abs=0.04)


def test_detects_missing_mouth_on_mouthless_face_and_mask() -> None:
    rgb, alpha, pose = _draw_character(mouth=False)
    layout = infer_character_layout(alpha, pose)
    feats = detect_face_features(rgb, alpha, layout, pose_keypoints=pose)
    assert feats.has_mouth is False

    rgb_m, alpha_m, pose_m = _draw_character(face_mask=True)
    layout_m = infer_character_layout(alpha_m, pose_m)
    feats_m = detect_face_features(rgb_m, alpha_m, layout_m, pose_keypoints=pose_m)
    assert feats_m.has_mouth is False


def test_face_editor_mode_overrides_mouth_and_glb_skips_absent_jaw(tmp_path: Path) -> None:
    pts = {
        "nariz": (0.50, 0.21),
        "menton": (0.50, 0.29),
        "hombro izq": (0.62, 0.35),
        "hombro der": (0.38, 0.35),
        "boca": (0.50, 0.25),
    }
    model = PointsModel(pts)
    assert model.cycle_mode() == "left_hand"
    assert model.cycle_mode() == "right_hand"
    assert model.cycle_mode() == "face"
    assert model.active_points() == ("nariz", "menton", "boca")
    _, _, vw, vh = model.viewport(1.0)
    assert vw < 0.6 and vh < 0.6

    # Clic derecho en `boca` la marca explícitamente como ausente (None) y persiste en JSON.
    model.update(0.50, 0.25, left=False, right=True, pick_radius=0.04)
    model.update(0.50, 0.25, left=False, right=False, pick_radius=0.04)
    saved = model.result()
    assert saved["boca"] is None

    pts_file = tmp_path / "pts.json"
    save_points(pts_file, saved)
    reloaded = load_points(pts_file)
    assert reloaded is not None and reloaded["boca"] is None
    manual_face = face_points_in_crop(reloaded, (0.0, 0.0, 1.0, 1.0))
    assert manual_face == {"mouth": None}

    # El .glb sin boca no anima `jaw`.
    rgb, alpha, pose = _draw_character(mouth=False)
    layout = infer_character_layout(alpha, pose)
    feats = detect_face_features(rgb, alpha, layout, pose_keypoints=pose)
    mesh = build_rigged_character_mesh(alpha, alpha * 0.5, layout, grid_height=80)
    atlas = np.full((32, 64, 4), 255, dtype=np.uint8)
    glb = tmp_path / "mouthless.glb"
    write_rigged_glb(mesh, atlas, glb, info={"face_features": feats.to_metadata()})

    asset = load_glb_avatar(glb)
    assert asset.face_rig.has_mouth is False

    rots = {b: quat_identity() for b in CANONICAL_BONES}
    rots["jaw"] = quat_from_axis_angle(
        np.array([1.0, 0.0, 0.0], dtype=np.float32), math.radians(25.0)
    )
    live_pose = AvatarPose(
        root_translation=np.zeros((3,), dtype=np.float32),
        local_rotations=rots,
        mouth_open=1.0,
        smile=0.8,
        blink_left=1.0,
        blink_right=1.0,
        gaze_xy=(0.5, 0.5),
        left_hand_openness=1.0,
        right_hand_openness=1.0,
        lower_body_blend=0.0,
    )
    mats = np.zeros((MAX_JOINTS, 4, 4), dtype=np.float32)
    compute_skin_matrices(asset, live_pose, mats)
    jaw_idx = asset.canonical_names.index("jaw")
    assert np.allclose(mats[jaw_idx], np.eye(4, dtype=np.float32), atol=1e-4)


def test_face_mode_works_when_mouth_was_saved_as_absent() -> None:
    """Regresión: con `boca=None` guardado, entrar al modo Cara fallaba con KeyError."""
    from curituber.app.points_editor import _render_view
    from curituber.avatar.pose_points import EDITABLE_POINTS

    pts = {name: (0.5, 0.1 + 0.05 * i) for i, name in enumerate(EDITABLE_POINTS)}
    pts["boca"] = None
    model = PointsModel(pts)
    while model.mode != "face":
        model.cycle_mode()

    assert "boca" in model.active_points() and "boca" in model.hidden
    assert model.nearest(*model.position["boca"]) == "boca"
    canvas, _ = _render_view(
        np.zeros((64, 48, 3), dtype=np.uint8), model, model.viewport(), (320, 240)
    )
    assert canvas.shape == (240, 320, 3)
    assert model.result()["boca"] is None  # Sigue marcada como ausente al guardar


def test_gpu_mouth_shader_animates_only_mouth_and_leaves_eyes_untouched(tmp_path: Path) -> None:
    """Valida en GPU que solo se anima la boca (si existe) y los ojos nunca se alteran."""
    import moderngl

    from curituber.avatar.back_texture import build_dual_texture_atlas
    from curituber.render.avatar_scene import SkinnedAvatarRenderer

    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception:  # noqa: BLE001 - sin contexto EGL la prueba se omite
        pytest.skip("Contexto EGL no disponible para render offscreen")

    def _make_asset(name: str, *, mouth: bool) -> object:
        rgb, alpha, pose = _draw_character(mouth=mouth)
        rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)])
        layout = infer_character_layout(alpha, pose)
        feats = detect_face_features(rgb, alpha, layout, pose_keypoints=pose)
        layout = feats.apply_to_layout(layout)
        atlas = build_dual_texture_atlas(rgba, alpha, layout)
        mesh = build_rigged_character_mesh(alpha, alpha * 0.6, layout, grid_height=110)
        glb = tmp_path / f"{name}.glb"
        write_rigged_glb(mesh, atlas, glb, info={"face_features": feats.to_metadata(layout)})
        return load_glb_avatar(glb)

    def _pose(
        *,
        blink_l: float = 0.0,
        blink_r: float = 0.0,
        mouth_open: float = 0.0,
        smile: float = 0.0,
        gaze: tuple[float, float] = (0.0, 0.0),
    ) -> AvatarPose:
        return AvatarPose(
            root_translation=np.zeros((3,), dtype=np.float32),
            local_rotations={b: quat_identity() for b in CANONICAL_BONES},
            mouth_open=mouth_open,
            smile=smile,
            blink_left=blink_l,
            blink_right=blink_r,
            gaze_xy=gaze,
            left_hand_openness=1.0,
            right_hand_openness=1.0,
            lower_body_blend=0.0,
        )

    def _render_img(
        rend: SkinnedAvatarRenderer, fbo: moderngl.Framebuffer, pose: AvatarPose
    ) -> np.ndarray:
        fbo.use()
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        rend.render(pose, aspect=1.0, camera_mode="upper")
        return np.frombuffer(fbo.read(components=4), dtype=np.uint8).reshape(240, 240, 4).copy()

    try:
        fbo = ctx.simple_framebuffer((240, 240), components=4)

        # 1) Personaje CON boca: boca abierta/sonrisa anima, pero blink/gaze no alteran nada.
        asset_mouth = _make_asset("with_mouth", mouth=True)
        assert asset_mouth.face_rig.has_shader_face is True
        rend_mouth = SkinnedAvatarRenderer(ctx, asset_mouth)
        img_neutral = _render_img(rend_mouth, fbo, _pose())
        img_eyes_only = _render_img(
            rend_mouth, fbo, _pose(blink_l=1.0, blink_r=1.0, gaze=(1.0, -1.0))
        )
        img_mouth = _render_img(rend_mouth, fbo, _pose(mouth_open=1.0, smile=0.5))
        rend_mouth.release()

        assert np.array_equal(img_neutral, img_eyes_only)
        diff_mouth = np.abs(
            img_mouth[:, :, :3].astype(int) - img_neutral[:, :, :3].astype(int)
        ).max(axis=2)
        assert int((diff_mouth > 20).sum()) >= 25

        # 2) Personaje SIN boca: ninguna expresión facial modifica el render.
        asset_none = _make_asset("mouthless", mouth=False)
        assert asset_none.face_rig.has_shader_face is False
        rend_none = SkinnedAvatarRenderer(ctx, asset_none)
        none_neutral = _render_img(rend_none, fbo, _pose())
        none_active = _render_img(
            rend_none,
            fbo,
            _pose(blink_l=1.0, blink_r=1.0, mouth_open=1.0, smile=1.0, gaze=(1.0, -1.0)),
        )
        rend_none.release()
        assert np.array_equal(none_neutral, none_active)

        fbo.release()
    finally:
        ctx.release()
