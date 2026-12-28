"""Pruebas unitarias e integración One-Shot del Hito 3 (Imagen -> Avatar 3D .glb)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from curituber.app.cli import main as cli_main
from curituber.avatar import build_or_load_avatar, compute_avatar_cache_path
from curituber.avatar.back_texture import build_dual_texture_atlas
from curituber.avatar.character import build_rigged_character_mesh
from curituber.avatar.glb_writer import write_rigged_glb
from curituber.avatar.landmarks import infer_character_layout
from curituber.core.math3d import quat_from_axis_angle, quat_identity
from curituber.core.types import AvatarPose
from curituber.render.avatar_scene import MAX_JOINTS, SkinnedAvatarRenderer, compute_skin_matrices
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.skeleton import CANONICAL_BONES


def _paint_test_character(
    size: int = 320,
    *,
    full_body: bool = True,
    transparent: bool = False,
) -> np.ndarray:
    bg = (0, 0, 0, 0) if transparent else (35, 95, 65, 255)
    im = Image.new("RGBA", (size, size), bg)
    d = ImageDraw.Draw(im)

    s = size / 320.0
    # Pelo oscuro en corona y sien
    d.ellipse([120 * s, 20 * s, 200 * s, 102 * s], fill=(42, 30, 35, 255))
    # Rostro claro + ojos azules + boca roja
    d.ellipse([132 * s, 38 * s, 188 * s, 96 * s], fill=(238, 205, 185, 255))
    d.rectangle([144 * s, 56 * s, 152 * s, 64 * s], fill=(20, 60, 220, 255))
    d.rectangle([168 * s, 56 * s, 176 * s, 64 * s], fill=(20, 60, 220, 255))
    d.rectangle([152 * s, 78 * s, 168 * s, 85 * s], fill=(215, 40, 45, 255))
    # Cuello
    d.rectangle([148 * s, 94 * s, 172 * s, 114 * s], fill=(230, 194, 172, 255))

    torso_bot = 192 * s if full_body else 296 * s
    # Torso + corbata roja al centro
    d.rectangle([118 * s, 110 * s, 202 * s, torso_bot], fill=(60, 120, 195, 255))
    d.rectangle(
        [153 * s, 114 * s, 167 * s, min(182 * s, torso_bot - 10 * s)], fill=(210, 45, 50, 255)
    )

    # Brazo derecho en imagen (x menor) rosado, brazo izquierdo (x mayor) celeste en pose A
    d.polygon(
        [(118 * s, 114 * s), (72 * s, 178 * s), (86 * s, 190 * s), (124 * s, 134 * s)],
        fill=(215, 110, 170, 255),
    )
    d.polygon(
        [(202 * s, 114 * s), (248 * s, 178 * s), (234 * s, 190 * s), (196 * s, 134 * s)],
        fill=(65, 195, 225, 255),
    )

    if full_body:
        d.rectangle([122 * s, 192 * s, 152 * s, 298 * s], fill=(40, 52, 78, 255))
        d.rectangle([168 * s, 192 * s, 198 * s, 298 * s], fill=(40, 52, 78, 255))
    return np.asarray(im, dtype=np.uint8)


def test_landmarks_and_silhouette_classification_and_back_atlas() -> None:
    rgba_full = _paint_test_character(320, full_body=True, transparent=True)
    alpha_full = rgba_full[:, :, 3].astype(np.float32) / 255.0
    layout_full = infer_character_layout(alpha_full, None)
    assert layout_full.is_full_body is True
    assert layout_full.sh_l[0] > layout_full.center_x > layout_full.sh_r[0]

    rgba_upper = _paint_test_character(320, full_body=False, transparent=True)
    alpha_upper = rgba_upper[:, :, 3].astype(np.float32) / 255.0
    layout_upper = infer_character_layout(alpha_upper, None)
    assert layout_upper.is_full_body is False

    atlas = build_dual_texture_atlas(rgba_full, alpha_full, layout_full)
    assert atlas.shape == (320, 640, 4)
    # Frente conserva boca roja en rostro; espalda la reemplaza por corona/cabello (no piel+rojo facial)
    front_face_patch = atlas[56:86, 144:176, :3]
    back_face_patch = atlas[56:86, 320 + 144 : 320 + 176, :3]
    assert float(front_face_patch[:, :, 0].max()) > 200.0
    assert float(back_face_patch[:, :, 0].mean()) < float(front_face_patch[:, :, 0].mean()) - 40.0

    # La manga derecha (rosada) y la izquierda (celeste) conservan su lado en la textura trasera
    assert float(atlas[160, 320 + 82, 0]) > float(atlas[160, 320 + 82, 2])  # Rosado R > B
    assert float(atlas[160, 320 + 238, 2]) > float(atlas[160, 320 + 238, 0])  # Celeste B > R


def test_rigged_mesh_and_glb_roundtrip_renders_front_and_back_360(tmp_path: Path) -> None:
    rgba = _paint_test_character(256, full_body=True, transparent=True)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    depth = (alpha * 0.75).astype(np.float32)
    layout = infer_character_layout(alpha, None)
    atlas = build_dual_texture_atlas(rgba, alpha, layout)
    mesh = build_rigged_character_mesh(alpha, depth, layout, grid_height=96)

    glb_path = tmp_path / "custom_avatar.glb"
    write_rigged_glb(mesh, atlas, glb_path)
    asset = load_glb_avatar(glb_path)

    assert set(asset.canonical_names) == set(CANONICAL_BONES)
    assert asset.texture_rgba is not None
    assert asset.texture_rgba.shape == atlas.shape
    assert np.all(asset.uvs >= 0.0) and np.all(asset.uvs <= 1.0)
    assert np.allclose(np.sum(asset.weights, axis=1), 1.0, atol=1e-4)

    idle_pose = AvatarPose(
        root_translation=np.zeros((3,), dtype=np.float32),
        local_rotations={b: quat_identity() for b in CANONICAL_BONES},
        mouth_open=0.0,
        smile=0.0,
        blink_left=0.0,
        blink_right=0.0,
        gaze_xy=(0.0, 0.0),
        left_hand_openness=1.0,
        right_hand_openness=1.0,
        lower_body_blend=1.0,
    )
    mats = np.zeros((MAX_JOINTS, 4, 4), dtype=np.float32)
    compute_skin_matrices(asset, idle_pose, mats)
    for j in range(len(asset.joint_names)):
        assert np.allclose(mats[j], np.eye(4, dtype=np.float32), atol=1e-4)

    import moderngl

    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception:  # noqa: BLE001 - sin contexto EGL la prueba se omite
        pytest.skip("Contexto EGL no disponible para render offscreen")

    try:
        fbo = ctx.simple_framebuffer((160, 160), components=4)
        fbo.use()
        rend = SkinnedAvatarRenderer(ctx, asset)

        # Render frontal (+Z) y espalda (giro 180° en cadera): ambos deben tener píxeles visibles (sin culling invertido)
        for yaw in (0.0, 180.0):
            ctx.clear(0.0, 0.0, 0.0, 0.0)
            rots = {b: quat_identity() for b in CANONICAL_BONES}
            rots["hips"] = quat_from_axis_angle(
                np.array([0.0, 1.0, 0.0], dtype=np.float32), math.radians(yaw)
            )
            pose = AvatarPose(
                root_translation=np.zeros((3,), dtype=np.float32),
                local_rotations=rots,
                mouth_open=0.0,
                smile=0.0,
                blink_left=0.0,
                blink_right=0.0,
                gaze_xy=(0.0, 0.0),
                left_hand_openness=1.0,
                right_hand_openness=1.0,
                lower_body_blend=1.0,
            )
            rend.render(pose, aspect=1.0, camera_mode="full")
            img = np.frombuffer(fbo.read(components=4), dtype=np.uint8).reshape(160, 160, 4)
            assert int(np.sum(img[:, :, 3] > 20)) > 400
        rend.release()
        fbo.release()
    finally:
        ctx.release()


def test_oneshot_onnx_pipeline_and_cache_reuse(tmp_path: Path) -> None:
    # Imagen opaca con fondo de color para ejercitar IS-Net + Depth Anything V2 Small + Pose + Caché
    rgba = _paint_test_character(320, full_body=True, transparent=False)
    img_path = tmp_path / "hero_ref.png"
    Image.fromarray(rgba[:, :, :3], mode="RGB").save(img_path)

    cache_dir = tmp_path / "cache"
    expected_path = compute_avatar_cache_path(
        img_path, cache_dir=cache_dir, grid_height=80, max_tex_dim=320
    )
    stages: list[tuple[int, int, str]] = []
    res1 = build_or_load_avatar(
        img_path,
        cache_dir=cache_dir,
        auto_download=False,
        prefer_gpu=False,
        grid_height=80,
        max_tex_dim=320,
        on_progress=lambda ev: stages.append((ev.phase_index, ev.phase_count, ev.phase_key)),
    )
    # El subproceso avisa de cada fase en orden (sin repetir ni saltarse ninguna).
    seen = list(dict.fromkeys(stages))
    assert seen == [(1, 4, "vision"), (2, 4, "face"), (3, 4, "mesh"), (4, 4, "save")]
    assert res1.cached is False
    assert res1.glb_path == expected_path
    assert res1.glb_path.exists()
    assert res1.vertex_count > 500 and res1.triangle_count > 500

    asset = load_glb_avatar(res1.glb_path)
    assert asset.texture_rgba is not None
    assert len(asset.canonical_names) == len(CANONICAL_BONES)

    # Segunda invocación debe resolver instantáneamente desde caché
    res2 = build_or_load_avatar(
        img_path,
        cache_dir=cache_dir,
        auto_download=False,
        prefer_gpu=False,
        grid_height=80,
        max_tex_dim=320,
    )
    assert res2.cached is True
    assert res2.glb_path == res1.glb_path

    # Subcomando CLI import-avatar
    cli_out = tmp_path / "cli_out.glb"
    rc = cli_main(
        ["import-avatar", str(img_path), "--out", str(cli_out), "--cpu-only", "--grid-height", "72"]
    )
    assert rc == 0
    assert cli_out.exists()
