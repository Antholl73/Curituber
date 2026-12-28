"""Pruebas unitarias de Hito 6.4: oclusiones Depth V2, modo cabeza refinado y tinte local."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from curituber.assets.mannequin import ensure_default_mannequin
from curituber.core.topology import (
    LEFT_EAR,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_SHOULDER,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_EAR,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)
from curituber.render.glb_loader import load_glb_avatar
from curituber.video.align import (
    _head_skull_anchor_uv,
    compute_avatar_model_matrix,
    make_video_camera,
    measure_avatar_metrics,
)
from curituber.video.compositor import _head_only_asset
from curituber.video.job import VideoJob
from curituber.video.lighting import (
    TemporalTintSmoother,
    composite_avatar_rgba,
    estimate_local_scene_tint,
)
from curituber.video.occlusion import compute_frame_occlusion, normalize_depth_map


def test_compute_frame_occlusion_detects_foreground_and_excludes_replaced_targets() -> None:
    h, w = 120, 160
    d_norm = np.full((h, w), 0.15, dtype=np.float32)  # Fondo lejano
    target = np.zeros((h, w), dtype=np.bool_)
    target[20:100, 60:100] = True
    d_norm[target] = 0.45  # Personaje en plano medio

    # Objeto real en primer plano a la izquierda (más cerca que el personaje).
    d_norm[50:115, 10:55] = 0.85

    # Otro personaje reemplazado (`body`) a la derecha también más cerca: NO debe ocluir con sus píxeles reales.
    other_body = np.zeros((h, w), dtype=np.bool_)
    other_body[30:110, 110:150] = True
    d_norm[other_body] = 0.90

    fg_u8, t_depth = compute_frame_occlusion(
        d_norm,
        target,
        target | other_body,
        has_visible_feet=False,
    )
    assert t_depth == pytest.approx(0.45, abs=0.02)
    # El objeto en primer plano se detecta con fuerza.
    assert int(fg_u8[80, 30]) >= 220
    # Ni el personaje ni el otro objetivo reemplazado aparecen como oclusores reales.
    assert int(fg_u8[target].max()) == 0
    assert int(fg_u8[other_body].max()) == 0
    # El fondo lejano tampoco aparece como oclusor.
    assert int(fg_u8[5, 5]) == 0


def test_compute_frame_occlusion_floor_guard_suppresses_flat_floor_only_when_feet_visible() -> None:
    h, w = 160, 120
    d_norm = np.full((h, w), 0.15, dtype=np.float32)
    target = np.zeros((h, w), dtype=np.bool_)
    target[25:115, 40:80] = True
    d_norm[target] = 0.45
    # Suelo / mesa estrictamente debajo de `y1 = 115`.
    d_norm[122:160, :] = 0.78

    # De pie con tobillos visibles: el suelo plano bajo los pies se descarta.
    fg_standing, _ = compute_frame_occlusion(d_norm, target, target, has_visible_feet=True)
    assert int(fg_standing.max()) == 0

    # Sin tobillos visibles (cortado detrás de una mesa): la mesa SÍ se conserva como oclusor.
    fg_table, _ = compute_frame_occlusion(d_norm, target, target, has_visible_feet=False)
    assert int(fg_table[140, 60]) >= 200

    # Incluso con tobillos visibles, un objeto que sube por delante de las piernas SÍ pasa.
    d_norm[85:160, 10:38] = 0.82
    fg_person, _ = compute_frame_occlusion(d_norm, target, target, has_visible_feet=True)
    assert int(fg_person[100, 24]) >= 200


def test_normalize_depth_map_rescales_and_resizes() -> None:
    raw = np.linspace(10.0, 50.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    norm = normalize_depth_map(raw, 64, 48)
    assert norm.shape == (48, 64)
    assert float(np.percentile(norm, 50)) == pytest.approx(0.49, abs=0.06)


def test_local_scene_tint_adapts_to_local_region_and_smooths_temporally() -> None:
    bg = np.full((100, 100, 3), (220, 220, 220), dtype=np.uint8)
    # Zona local oscura azulada donde está el personaje.
    bg[20:80, 20:80] = (20, 40, 90)
    box = np.array([0.30, 0.30, 0.70, 0.70], dtype=np.float32)

    gain_local, lift_local = estimate_local_scene_tint(bg, box, tint_strength=0.40)
    gain_global, _ = estimate_local_scene_tint(bg, None, tint_strength=0.40)

    # El muestreo local percibe la escena más oscura y más azulada que el promedio global.
    assert float(gain_local.mean()) < float(gain_global.mean())
    assert float(gain_local[2]) > float(gain_local[0])
    assert float(lift_local.min()) >= 0.0

    # El suavizador temporal amortigua un flash repentino en un solo frame.
    smoother = TemporalTintSmoother(alpha=0.20)
    g0, _ = smoother.update(bg, box, tint_strength=0.40)
    flash = np.full_like(bg, 250)
    g1, _ = smoother.update(flash, box, tint_strength=0.40)
    g_raw_flash, _ = estimate_local_scene_tint(flash, box, tint_strength=0.40)
    assert float(g0.mean()) < float(g1.mean()) < float(g_raw_flash.mean())


def test_composite_avatar_rgba_restores_sharp_orig_rgb_on_soft_occlusion() -> None:
    clean_bg = np.full((32, 32, 3), (120, 120, 120), dtype=np.uint8)
    orig_rgb = np.full((32, 32, 3), (30, 210, 40), dtype=np.uint8)
    avatar = np.zeros((32, 32, 4), dtype=np.uint8)
    avatar[4:28, 4:28] = (210, 50, 50, 255)
    # Máscara compacta a mitad de resolución tapando la mitad superior.
    occ_small = np.zeros((16, 16), dtype=np.uint8)
    occ_small[:8, :] = 255

    out = np.empty_like(clean_bg)
    composite_avatar_rgba(
        clean_bg,
        avatar,
        out,
        tint_strength=0.0,
        fg_occlusion_mask=occ_small,
        orig_rgb=orig_rgb,
    )
    # Mitad superior restaurada desde `orig_rgb` nítido (verde).
    assert int(out[6, 16, 1]) > 190 and int(out[6, 16, 0]) < 50
    # Mitad inferior muestra el avatar (rojo).
    assert int(out[22, 16, 0]) > 190 and int(out[22, 16, 1]) < 70


def test_head_mode_skull_anchor_and_big_head_scale(tmp_path: Path) -> None:
    # Perfil mirando a la derecha: nariz adelante (0.60), oreja izquierda en el centro del cráneo (0.48).
    pose_profile = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose_profile[NOSE] = (0.60, 0.30, 0.90)
    pose_profile[LEFT_EYE] = (0.57, 0.27, 0.85)
    pose_profile[LEFT_EAR] = (0.48, 0.28, 0.85)
    anchor = _head_skull_anchor_uv(pose_profile)
    assert anchor is not None
    # El ancla debe centrarse sobre el cráneo (entre nariz y oreja), no en la punta de la nariz.
    assert 0.50 <= anchor[0] <= 0.56

    # Niño / anime con cabeza proporcionalmente grande respecto a unos hombros muy estrechos.
    pose_big_head = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose_big_head[NOSE] = (0.50, 0.28, 0.95)
    pose_big_head[LEFT_EYE] = (0.55, 0.25, 0.95)
    pose_big_head[RIGHT_EYE] = (0.45, 0.25, 0.95)
    pose_big_head[LEFT_EAR] = (0.60, 0.27, 0.90)
    pose_big_head[RIGHT_EAR] = (0.40, 0.27, 0.90)
    pose_big_head[LEFT_SHOULDER] = (0.56, 0.44, 0.90)
    pose_big_head[RIGHT_SHOULDER] = (0.44, 0.44, 0.90)
    pose_big_head[LEFT_HIP] = (0.54, 0.62, 0.85)
    pose_big_head[RIGHT_HIP] = (0.46, 0.62, 0.85)
    box = np.array([0.35, 0.14, 0.65, 0.80], dtype=np.float32)

    glb = ensure_default_mannequin(cache_dir=tmp_path)
    asset = load_glb_avatar(glb)
    metrics = measure_avatar_metrics(asset)
    head_only = _head_only_asset(asset, metrics)
    assert 0 < len(head_only.indices) < len(asset.indices)

    _, _, vis_w, vis_h = make_video_camera(854, 480)
    m_head = compute_avatar_model_matrix(pose_big_head, box, metrics, vis_w, vis_h, mode="head")
    m_body = compute_avatar_model_matrix(pose_big_head, box, metrics, vis_w, vis_h, mode="body")
    # En modo cabeza, unos hombros estrechos no deben encoger la cabeza por debajo de su tamaño real.
    assert float(m_head[0, 0]) > float(m_body[0, 0]) * 1.10


def test_video_job_occlusion_roundtrip(tmp_path: Path) -> None:
    job = VideoJob(tmp_path / "job")
    job.ensure_dirs()
    fg = np.zeros((4, 24, 32), dtype=np.uint8)
    fg[2, 5:15, 5:15] = 200
    td = np.array([0.3, 0.4, 0.5, 0.6], dtype=np.float32)
    dst = job.occlusion_path(0, 1)
    np.savez_compressed(dst, fg_masks=fg, target_depth=td, occlusion_sig=np.array("sig123"))

    assert job.occlusion_matches(0, 1, "sig123") is True
    assert job.occlusion_matches(0, 1, "other") is False
    loaded = job.load_occlusion(0, 1)
    assert loaded is not None
    assert np.array_equal(loaded[0], fg)
    assert np.allclose(loaded[1], td)
