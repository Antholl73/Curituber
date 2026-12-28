"""Pruebas unitarias de la base de video (Paso 1 de Hito 6)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from curituber.assets.mannequin import ensure_default_mannequin
from curituber.core.topology import (
    HAND_LANDMARK_COUNT,
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.solver import HumanoidRetargeter, RetargetConfig
from curituber.video.align import (
    compute_avatar_model_matrix,
    compute_shot_model_matrices,
    make_video_camera,
    measure_avatar_metrics,
)
from curituber.video.compositor import composite_avatar_rgba
from curituber.video.contracts import CharacterTrack, PointPrompt, Shot, TargetSpec, VideoMeta
from curituber.video.depth import _interpolate_and_smooth_depth, sample_relative_pose_depth
from curituber.video.hand_track import (
    _drop_short_islands,
    _interpolate_and_smooth_hand,
    _reject_palm_flips,
)
from curituber.video.io import FfmpegVideoWriter, VideoFrameReader, probe_video
from curituber.video.job import VideoJob, compute_job_dir
from curituber.video.pose_adapter import compute_shot_yaw_series, track_frame_to_tracking_frame
from curituber.video.pose_track import (
    _fix_anatomical_arm_swaps,
    _fix_brief_whole_body_mirror_flips,
    _reject_isolated_orientation_flips,
    _rotate_points_back,
    _unswap_crossed_arms,
    smooth_track_offline,
)
from curituber.video.scenes import (
    _frame_signature,
    detect_shots,
    detect_shots_from_scores,
    frame_cut_score,
)


def test_importing_video_package_does_not_load_onnx_or_moderngl() -> None:
    """Importar `curituber.video` desde el menú o CLI nunca debe cargar ONNX ni OpenGL."""
    code = (
        "import sys, curituber.video; "
        "assert 'onnxruntime' not in sys.modules; "
        "assert 'moderngl' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_detect_shots_from_scores_splits_cleanly() -> None:
    scores = np.full((59,), 0.05, dtype=np.float32)
    scores[19] = 0.85  # Corte en frame 20
    scores[21] = 0.90  # Muy cerca del anterior (< min_shot_frames): debe ignorarse
    scores[39] = 0.72  # Corte en frame 40
    shots = detect_shots_from_scores(scores, 60, threshold=0.42, min_shot_frames=10)
    assert [(s.start_frame, s.end_frame) for s in shots] == [(0, 20), (20, 40), (40, 60)]


def test_io_roundtrip_odd_dimensions_and_scene_detection(tmp_path: Path) -> None:
    """Exporta un clip sintético con altura impar y dos planos distintos, lo lee y detecta corte."""
    out_mp4 = tmp_path / "synth.mp4"
    w, h = 160, 121  # Altura impar: ffmpeg debe rellenar a 122 automáticamente
    red = np.full((h, w, 3), (220, 30, 30), dtype=np.uint8)
    blue = np.full((h, w, 3), (20, 60, 230), dtype=np.uint8)

    with FfmpegVideoWriter(out_mp4, w, h, 24.0) as writer:
        for _ in range(18):
            writer.write_rgb(red)
        for _ in range(18):
            writer.write_rgb(blue)

    meta = probe_video(out_mp4)
    assert meta.width == 160
    assert meta.height == 122
    assert meta.frame_count == 36
    assert meta.has_audio is False

    with VideoFrameReader(out_mp4) as reader:
        frames = [rgb.copy() for _, rgb in reader.iter_rgb(0, 5)]
    assert len(frames) == 5
    assert frames[0][10, 10, 0] > 180

    shots = detect_shots(out_mp4, threshold=0.35, min_shot_s=0.3)
    assert len(shots) == 2
    assert shots[0].start_frame == 0
    assert shots[0].end_frame == 18
    assert shots[1].start_frame == 18
    assert shots[1].end_frame == 36


def test_video_job_persistence_roundtrip(tmp_path: Path) -> None:
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"0123456789" * 100)
    job_dir = compute_job_dir(fake_video, cache_dir=tmp_path / "cache")
    job = VideoJob(job_dir)

    meta = VideoMeta(
        path=fake_video, width=854, height=480, fps=30.0, frame_count=120, duration_s=4.0
    )
    shots = [Shot(0, 0, 60), Shot(1, 60, 120)]
    targets = [
        TargetSpec(
            target_id=0,
            shot_index=0,
            avatar_glb=tmp_path / "a.glb",
            mode="body",
            prompts=(PointPrompt(0.5, 0.4, True),),
        )
    ]
    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=10,
        pose_2d=np.zeros((10, POSE_LANDMARK_COUNT, 3), dtype=np.float32),
        boxes=np.tile(np.array([0.2, 0.1, 0.8, 0.9], dtype=np.float32), (10, 1)),
        mouth_open=np.linspace(0.0, 1.0, 10, dtype=np.float32),
        valid=np.ones((10,), dtype=np.bool_),
    )

    job.save_meta(meta)
    job.save_shots(shots)
    job.save_targets(targets)
    job.save_track(track)

    assert job.load_meta() == meta
    assert job.load_shots() == shots
    assert job.load_targets() == targets
    loaded = job.load_track(0, 0)
    assert loaded is not None
    assert loaded.frame_count == 10
    assert np.allclose(loaded.mouth_open, track.mouth_open)


def test_smooth_track_offline_interpolates_short_gaps() -> None:
    n = 12
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    boxes = np.zeros((n, 4), dtype=np.float32)
    valid = np.ones((n,), dtype=np.bool_)
    for i in range(n):
        x = 0.2 + 0.05 * i
        pose[i, NOSE] = (x, 0.3, 0.9)
        boxes[i] = (x - 0.1, 0.1, x + 0.1, 0.8)

    # Simular 2 frames perdidos en el centro.
    valid[5:7] = False
    pose[5:7, NOSE] = (0.0, 0.0, 0.0)
    boxes[5:7] = 0.0

    raw = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=n,
        pose_2d=pose,
        boxes=boxes,
        mouth_open=np.zeros((n,), dtype=np.float32),
        valid=valid,
    )
    smoothed = smooth_track_offline(raw, radius=1, max_gap=4)
    assert bool(smoothed.valid[5]) is True
    assert bool(smoothed.valid[6]) is True
    assert 0.40 < float(smoothed.pose_2d[5, NOSE, 0]) < 0.50
    assert float(smoothed.pose_2d[5, NOSE, 2]) >= 0.40


def test_pose_adapter_and_align_integrate_with_retargeter(tmp_path: Path) -> None:
    pose = np.zeros((1, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    # Persona de frente centrada en imagen 16:9.
    pose[0, NOSE] = (0.50, 0.22, 0.95)
    pose[0, LEFT_EYE] = (0.52, 0.20, 0.90)
    pose[0, RIGHT_EYE] = (0.48, 0.20, 0.90)
    pose[0, LEFT_SHOULDER] = (0.58, 0.35, 0.95)
    pose[0, RIGHT_SHOULDER] = (0.42, 0.35, 0.95)
    pose[0, LEFT_HIP] = (0.55, 0.60, 0.90)
    pose[0, RIGHT_HIP] = (0.45, 0.60, 0.90)
    pose[0, LEFT_ANKLE] = (0.55, 0.90, 0.85)
    pose[0, RIGHT_ANKLE] = (0.45, 0.90, 0.85)

    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=1,
        pose_2d=pose,
        boxes=np.array([[0.35, 0.12, 0.65, 0.95]], dtype=np.float32),
        mouth_open=np.array([0.6], dtype=np.float32),
        valid=np.array([True]),
    )
    tf_quiet = track_frame_to_tracking_frame(track, 0, fps=30.0, image_aspect=16.0 / 9.0)
    assert tf_quiet.pose_detected is True
    assert tf_quiet.face_detected is True
    assert abs(tf_quiet.posture.body_yaw_deg) < 15.0
    assert tf_quiet.mouth_open_effective == 0.0

    tf = track_frame_to_tracking_frame(
        track, 0, fps=30.0, image_aspect=16.0 / 9.0, allow_mouth=True
    )
    retargeter = HumanoidRetargeter()
    avatar_pose = retargeter.solve(tf)
    assert avatar_pose.mouth_open == pytest.approx(0.6, abs=0.05)

    glb = ensure_default_mannequin(cache_dir=tmp_path)
    asset = load_glb_avatar(glb)
    metrics = measure_avatar_metrics(asset)
    assert metrics.height > 1.0
    _, _, vis_w, vis_h = make_video_camera(480, 854)  # Vertical 9:16
    m_body = compute_avatar_model_matrix(pose[0], track.boxes[0], metrics, vis_w, vis_h, mode="body")
    m_head = compute_avatar_model_matrix(pose[0], track.boxes[0], metrics, vis_w, vis_h, mode="head")
    assert m_body.shape == (4, 4) and np.all(np.isfinite(m_body))
    assert m_head.shape == (4, 4) and np.all(np.isfinite(m_head))
    assert m_body[0, 0] > 0.1 and m_head[0, 0] > 0.1


def test_composite_avatar_rgba_respects_alpha_and_occlusion() -> None:
    bg = np.full((16, 16, 3), (100, 100, 100), dtype=np.uint8)
    fg = np.zeros((16, 16, 4), dtype=np.uint8)
    fg[4:12, 4:12] = (200, 40, 40, 255)
    occ = np.zeros((16, 16), dtype=np.uint8)
    occ[4:8, 4:12] = 255  # Mitad superior tapada por un objeto del primer plano

    out = np.empty_like(bg)
    composite_avatar_rgba(bg, fg, out, tint_strength=0.0, fg_occlusion_mask=occ)
    # Zona visible del avatar
    assert tuple(out[10, 8]) == (200, 40, 40)
    # Zona ocluida conserva el fondo
    assert tuple(out[5, 8]) == (100, 100, 100)
    # Fuera del avatar conserva el fondo
    assert tuple(out[0, 0]) == (100, 100, 100)


def test_seated_pose_lifts_knees_forward_and_synthesizes_hanging_shins() -> None:
    pose = np.zeros((1, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose[0, NOSE] = (0.50, 0.34, 0.90)
    pose[0, LEFT_SHOULDER] = (0.55, 0.44, 0.70)
    pose[0, RIGHT_SHOULDER] = (0.45, 0.44, 0.70)
    pose[0, LEFT_HIP] = (0.54, 0.69, 0.60)
    pose[0, RIGHT_HIP] = (0.46, 0.69, 0.60)
    # Rodillas casi a la altura de la cadera (persona sentada de frente) y tobillos sin detectar.
    pose[0, LEFT_KNEE] = (0.59, 0.76, 0.35)
    pose[0, RIGHT_KNEE] = (0.41, 0.76, 0.35)

    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=1,
        pose_2d=pose,
        boxes=np.array([[0.30, 0.25, 0.70, 0.90]], dtype=np.float32),
        mouth_open=np.array([0.8], dtype=np.float32),
        valid=np.array([True]),
    )
    tf = track_frame_to_tracking_frame(track, 0, fps=30.0, image_aspect=16.0 / 9.0)
    assert tf.posture.lower_body_blend == 1.0
    # En MediaPipe world, -Z apunta hacia la cámara (en OpenGL +Z hacia delante).
    assert float(tf.pose_world[LEFT_KNEE, 2]) < -0.20
    assert float(tf.pose_world[RIGHT_KNEE, 2]) < -0.20
    # Tobillos sintetizados colgando debajo de las rodillas.
    assert float(tf.pose_visibility[LEFT_ANKLE]) >= 0.50
    assert float(tf.pose_world[LEFT_ANKLE, 1]) > float(tf.pose_world[LEFT_KNEE, 1]) + 0.30


def test_smooth_track_offline_rejects_bimodal_wrist_spike() -> None:
    n = 15
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    boxes = np.tile(np.array([0.3, 0.2, 0.7, 0.9], dtype=np.float32), (n, 1))
    valid = np.ones((n,), dtype=np.bool_)
    for i in range(n):
        pose[i, LEFT_SHOULDER] = (0.56, 0.44, 0.70)
        pose[i, RIGHT_SHOULDER] = (0.44, 0.44, 0.70)
        pose[i, LEFT_HIP] = (0.54, 0.69, 0.65)
        pose[i, RIGHT_HIP] = (0.46, 0.69, 0.65)
        pose[i, LEFT_WRIST] = (0.65, 0.62, 0.55)
    # Salto brusco de baja confianza en el frame central (mano loca)
    pose[7, LEFT_WRIST] = (0.65, 0.40, 0.34)

    raw = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=n,
        pose_2d=pose,
        boxes=boxes,
        mouth_open=np.zeros((n,), dtype=np.float32),
        valid=valid,
    )
    smoothed = smooth_track_offline(raw)
    assert abs(float(smoothed.pose_2d[7, LEFT_WRIST, 1]) - 0.62) < 0.03


def test_waist_up_cropped_shot_does_not_trigger_false_sitting() -> None:
    pose = np.zeros((1, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose[0, NOSE] = (0.50, 0.30, 0.85)
    pose[0, LEFT_SHOULDER] = (0.58, 0.48, 0.70)
    pose[0, RIGHT_SHOULDER] = (0.42, 0.48, 0.70)
    pose[0, LEFT_HIP] = (0.56, 0.82, 0.55)
    pose[0, RIGHT_HIP] = (0.44, 0.82, 0.55)
    # Rodillas alucinadas en el borde inferior con baja confianza (plano de cintura para arriba).
    pose[0, LEFT_KNEE] = (0.56, 0.90, 0.32)
    pose[0, RIGHT_KNEE] = (0.44, 0.90, 0.32)

    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=1,
        pose_2d=pose,
        boxes=np.array([[0.30, 0.20, 0.70, 0.95]], dtype=np.float32),
        mouth_open=np.zeros((1,), dtype=np.float32),
        valid=np.array([True]),
    )
    tf = track_frame_to_tracking_frame(track, 0, fps=30.0, image_aspect=16.0 / 9.0)
    assert tf.posture.lower_body_blend == 0.0
    assert float(tf.pose_visibility[LEFT_KNEE]) == 0.0


def test_shot_model_matrices_suppress_scale_spike_and_center_head(tmp_path: Path) -> None:
    glb = ensure_default_mannequin(cache_dir=tmp_path)
    metrics = measure_avatar_metrics(load_glb_avatar(glb))
    assert metrics.face_center_y > metrics.head_y

    n = 11
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    boxes = np.tile(np.array([0.3, 0.15, 0.7, 0.90], dtype=np.float32), (n, 1))
    valid = np.ones((n,), dtype=np.bool_)
    for i in range(n):
        pose[i, NOSE] = (0.50, 0.25, 0.85)
        pose[i, LEFT_EYE] = (0.52, 0.23, 0.85)
        pose[i, RIGHT_EYE] = (0.48, 0.23, 0.85)
        pose[i, LEFT_SHOULDER] = (0.57, 0.38, 0.75)
        pose[i, RIGHT_SHOULDER] = (0.43, 0.38, 0.75)
        pose[i, LEFT_HIP] = (0.55, 0.65, 0.70)
        pose[i, RIGHT_HIP] = (0.45, 0.65, 0.70)
    # Simular un frame corrupto con cadera disparada hacia arriba (encogimiento falso).
    pose[5, LEFT_HIP] = (0.55, 0.45, 0.70)
    pose[5, RIGHT_HIP] = (0.45, 0.45, 0.70)

    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=n,
        pose_2d=pose,
        boxes=boxes,
        mouth_open=np.zeros((n,), dtype=np.float32),
        valid=valid,
    )
    _, _, vw, vh = make_video_camera(854, 480)
    mats = compute_shot_model_matrices(track, metrics, vw, vh, mode="body")
    scales = [float(m[0, 0]) for m in mats]
    # El frame 5 no debe hundirse respecto a los vecinos.
    assert abs(scales[5] - scales[2]) / max(1e-4, scales[2]) < 0.15

    # En modo cabeza, el punto `face_center_y` del avatar debe proyectarse a `wy` de la cara.
    m_head = compute_avatar_model_matrix(pose[0], boxes[0], metrics, vw, vh, mode="head")
    face_y_world = float(m_head[1, 1]) * metrics.face_center_y + float(m_head[1, 3])
    expected_y = (0.5 - (0.25 * 2.0 + 0.23 * 2.4) / 4.4) * vh
    assert face_y_world == pytest.approx(expected_y, abs=0.05)


def test_multiruler_scale_resists_foreshortened_torso_and_applies_margin(tmp_path: Path) -> None:
    glb = ensure_default_mannequin(cache_dir=tmp_path)
    metrics = measure_avatar_metrics(load_glb_avatar(glb))
    assert metrics.upper_arm_len > 0.15
    assert metrics.head_width > 0.14

    _, _, vw, vh = make_video_camera(854, 480)
    pose = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    box = np.array([0.30, 0.15, 0.70, 0.90], dtype=np.float32)

    # Escala real objetivo = 1.5 (en metros de mundo por metro de avatar).
    s_true = 1.5
    sh_y = 0.42
    half_sh_u = 0.5 * (metrics.shoulders_width * s_true) / vw
    pose[NOSE] = (0.50, sh_y - (metrics.neck_to_face * s_true) / vh, 0.90)
    pose[LEFT_SHOULDER] = (0.50 + half_sh_u, sh_y, 0.90)
    pose[RIGHT_SHOULDER] = (0.50 - half_sh_u, sh_y, 0.90)
    # Brazos desplegados sin escorzo a escala 1.5.
    arm_du = (metrics.upper_arm_len * s_true) / vw
    pose[LEFT_ELBOW] = (0.50 + half_sh_u + arm_du, sh_y, 0.85)
    pose[RIGHT_ELBOW] = (0.50 - half_sh_u - arm_du, sh_y, 0.85)
    # Torso acortado un 35 % por inclinarse hacia delante.
    short_torso_dv = (0.65 * metrics.torso_height * s_true) / vh
    pose[LEFT_HIP] = (0.50 + 0.6 * half_sh_u, sh_y + short_torso_dv, 0.80)
    pose[RIGHT_HIP] = (0.50 - 0.6 * half_sh_u, sh_y + short_torso_dv, 0.80)

    m_exact = compute_avatar_model_matrix(pose, box, metrics, vw, vh, mode="body", scale_margin=1.0)
    m_cov = compute_avatar_model_matrix(pose, box, metrics, vw, vh, mode="body", scale_margin=1.15)
    # No debe hundirse al 65 % por el torso inclinado: se mantiene cerca de la escala real 1.5.
    assert float(m_exact[0, 0]) >= 1.35
    # El margen 1.15 amplía el tamaño exactamente 15 %.
    assert float(m_cov[0, 0]) == pytest.approx(float(m_exact[0, 0]) * 1.15, rel=0.01)


def test_rotate_points_back_inverts_cv2_rotations() -> None:
    pts = np.array([[0.25, 0.40, 0.90]], dtype=np.float32)
    # 90° CW: x' = 1 - y, y' = x
    cw = np.array([[1.0 - 0.40, 0.25, 0.90]], dtype=np.float32)
    assert np.allclose(_rotate_points_back(cw, cv2.ROTATE_90_CLOCKWISE), pts, atol=1e-5)
    # 90° CCW: x' = y, y' = 1 - x
    ccw = np.array([[0.40, 1.0 - 0.25, 0.90]], dtype=np.float32)
    assert np.allclose(_rotate_points_back(ccw, cv2.ROTATE_90_COUNTERCLOCKWISE), pts, atol=1e-5)
    # 180°: x' = 1 - x, y' = 1 - y
    rot180 = np.array([[0.75, 0.60, 0.90]], dtype=np.float32)
    assert np.allclose(_rotate_points_back(rot180, cv2.ROTATE_180), pts, atol=1e-5)


def test_acrobatic_handstand_rotates_body_180_and_anchors_shoulders(tmp_path: Path) -> None:
    glb = ensure_default_mannequin(cache_dir=tmp_path)
    metrics = measure_avatar_metrics(load_glb_avatar(glb))
    pose = np.zeros((1, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    # Pino de cabeza: caderas arriba (y=0.35), hombros abajo (y=0.65), nariz abajo (y=0.76).
    pose[0, LEFT_HIP] = (0.46, 0.35, 0.85)
    pose[0, RIGHT_HIP] = (0.54, 0.35, 0.85)
    pose[0, LEFT_SHOULDER] = (0.44, 0.65, 0.85)
    pose[0, RIGHT_SHOULDER] = (0.56, 0.65, 0.85)
    pose[0, NOSE] = (0.50, 0.76, 0.80)
    pose[0, LEFT_KNEE] = (0.46, 0.18, 0.75)
    pose[0, RIGHT_KNEE] = (0.54, 0.18, 0.75)

    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=1,
        pose_2d=pose,
        boxes=np.array([[0.30, 0.10, 0.70, 0.85]], dtype=np.float32),
        mouth_open=np.zeros((1,), dtype=np.float32),
        valid=np.array([True]),
    )
    tf = track_frame_to_tracking_frame(track, 0, fps=30.0, image_aspect=16.0 / 9.0)
    assert abs(tf.posture.hip_roll_deg) > 160.0
    assert tf.face_detected is False  # Evita forzar cuello erguido en pino

    retargeter = HumanoidRetargeter(config=RetargetConfig(max_hip_roll_deg=180.0))
    av_pose = retargeter.solve(tf)
    # Cuaternión de hips rotado ~180° en Z: |w| cercano a 0 y |z| cercano a 1.
    assert abs(float(av_pose.local_rotations["hips"][2])) > 0.90

    _, _, vw, vh = make_video_camera(854, 480)
    mat = compute_shot_model_matrices(track, metrics, vw, vh, mode="body")[0]
    sc = float(mat[0, 0])
    # Con el cuerpo invertido 180°, el hombro local está en (hips_y - torso_height).
    inverted_sh_y = (metrics.hips_y - metrics.torso_height) * sc + float(mat[1, 3])
    expected_sh_y = (0.5 - 0.65) * vh
    assert inverted_sh_y == pytest.approx(expected_sh_y, abs=0.05)


def test_hand_interpolation_persistence_and_finger_retargeting(tmp_path: Path) -> None:
    n = 7
    lw = np.zeros((n, HAND_LANDMARK_COUNT, 3), dtype=np.float32)
    li = np.zeros((n, HAND_LANDMARK_COUNT, 2), dtype=np.float32)
    lo = np.full((n,), 0.5, dtype=np.float32)
    lv = np.zeros((n,), dtype=np.bool_)

    # Construir un puño cerrado simple en frames pares (stride=2).
    fist = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
    fist[5] = (0.03, -0.07, 0.0)
    fist[9] = (0.00, -0.08, 0.0)
    fist[17] = (-0.03, -0.07, 0.0)
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        base = fist[mcp]
        fist[pip] = base + np.array([0.0, -0.02, -0.02], dtype=np.float32)
        fist[dip] = base + np.array([0.0, 0.01, -0.03], dtype=np.float32)
        fist[tip] = base + np.array([0.0, 0.03, -0.01], dtype=np.float32)
    fist[1:5] = np.array(
        [[0.02, -0.02, 0.0], [0.03, -0.04, -0.01], [0.01, -0.05, -0.02], [-0.01, -0.05, -0.02]],
        dtype=np.float32,
    )

    for i in (0, 2, 4, 6):
        lw[i] = fist
        li[i] = 0.5
        lo[i] = 0.05
        lv[i] = True

    lw_s, li_s, lo_s, lv_s = _interpolate_and_smooth_hand(
        lw, li, lo, lv, max_gap=4, radius=1, min_run=1
    )
    assert bool(lv_s.all()) is True
    assert float(lo_s[3]) < 0.15

    # Verificar persistencia en VideoJob y que HumanoidRetargeter flexiona los dedos.
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose[:, NOSE] = (0.50, 0.25, 0.90)
    pose[:, LEFT_SHOULDER] = (0.57, 0.38, 0.90)
    pose[:, RIGHT_SHOULDER] = (0.43, 0.38, 0.90)
    pose[:, LEFT_ELBOW] = (0.64, 0.50, 0.85)
    pose[:, LEFT_WRIST] = (0.66, 0.62, 0.85)
    pose[:, LEFT_HIP] = (0.55, 0.66, 0.85)
    pose[:, RIGHT_HIP] = (0.45, 0.66, 0.85)
    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=n,
        pose_2d=pose,
        boxes=np.tile(np.array([0.3, 0.15, 0.7, 0.9], dtype=np.float32), (n, 1)),
        mouth_open=np.zeros((n,), dtype=np.float32),
        valid=np.ones((n,), dtype=np.bool_),
        left_hand_world=lw_s,
        left_hand_image=li_s,
        left_hand_openness=lo_s,
        left_hand_valid=lv_s,
    )
    job = VideoJob(tmp_path / "job")
    job.save_track(track)
    loaded = job.load_track(0, 0)
    assert loaded is not None and loaded.left_hand_valid is not None
    assert bool(loaded.left_hand_valid[3]) is True

    tf = track_frame_to_tracking_frame(loaded, 3, fps=30.0, image_aspect=16.0 / 9.0)
    assert tf.left_hand_detected is True
    av_pose = HumanoidRetargeter().solve(tf)
    # Con puño cerrado, el dedo índice tiene una rotación distinta de la identidad.
    assert abs(float(av_pose.local_rotations["leftIndex"][3])) < 0.92


def test_reject_isolated_orientation_flip_cleans_blurry_spin_glitch() -> None:
    n = 12
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    valid = np.ones((n,), dtype=np.bool_)
    # Erguido en todo el plano: hombros arriba (y=0.35), caderas abajo (y=0.65).
    for i in range(n):
        pose[i, LEFT_SHOULDER] = (0.55, 0.35, 0.70)
        pose[i, RIGHT_SHOULDER] = (0.45, 0.35, 0.70)
        pose[i, LEFT_HIP] = (0.54, 0.65, 0.70)
        pose[i, RIGHT_HIP] = (0.46, 0.65, 0.70)
    # Simular un falso disparo acrobático de 2 frames (hombros girados 90° a la izquierda).
    for i in (5, 6):
        pose[i, LEFT_SHOULDER] = (0.35, 0.50, 0.40)
        pose[i, RIGHT_SHOULDER] = (0.35, 0.55, 0.40)
        pose[i, LEFT_HIP] = (0.65, 0.50, 0.40)
        pose[i, RIGHT_HIP] = (0.65, 0.55, 0.40)

    cleaned = _reject_isolated_orientation_flips(pose, valid)
    assert float(cleaned[5, LEFT_SHOULDER, 2]) == 0.0
    assert float(cleaned[6, LEFT_SHOULDER, 2]) == 0.0
    assert float(cleaned[4, LEFT_SHOULDER, 2]) == pytest.approx(0.70)
    assert float(cleaned[7, LEFT_SHOULDER, 2]) == pytest.approx(0.70)


def test_hand_stability_filters_drop_blips_and_palm_flips() -> None:
    valid = np.array([False, True, True, False, False, True, True, True, True, False])
    pruned = _drop_short_islands(valid, min_len=4)
    assert list(pruned) == [False, False, False, False, False, True, True, True, True, False]

    # Simular palma mirando a cámara (+Z) excepto un frame invertido (-Z) en el centro.
    world = np.zeros((7, HAND_LANDMARK_COUNT, 3), dtype=np.float32)
    world[:, 9] = (0.0, -0.08, 0.0)
    world[:, 5] = (0.03, -0.07, 0.0)
    world[:, 17] = (-0.03, -0.07, 0.0)
    # Invertir índice y meñique en frame 3 -> normal girada 180°.
    world[3, 5] = (-0.03, -0.07, 0.0)
    world[3, 17] = (0.03, -0.07, 0.0)
    mask = np.ones((7,), dtype=np.bool_)
    no_flips = _reject_palm_flips(world, mask, radius=2)
    assert bool(no_flips[3]) is False
    assert bool(no_flips[2]) is True and bool(no_flips[4]) is True


def test_closeup_face_scales_by_head_and_anchors_on_face(tmp_path: Path) -> None:
    glb = ensure_default_mannequin(cache_dir=tmp_path)
    metrics = measure_avatar_metrics(load_glb_avatar(glb))
    _, _, vw, vh = make_video_camera(854, 480)

    # Primerísimo plano de cara (hombros y caderas apretados al borde inferior, como Misha en prueba_09).
    pose = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose[NOSE] = (0.45, 0.50, 0.95)
    pose[LEFT_EYE] = (0.52, 0.44, 0.96)
    pose[RIGHT_EYE] = (0.38, 0.44, 0.96)
    pose[LEFT_EAR] = (0.62, 0.48, 0.88)
    pose[RIGHT_EAR] = (0.28, 0.48, 0.88)
    pose[LEFT_SHOULDER] = (0.68, 0.96, 0.65)
    pose[RIGHT_SHOULDER] = (0.22, 0.96, 0.65)
    pose[LEFT_HIP] = (0.60, 1.00, 0.30)
    pose[RIGHT_HIP] = (0.30, 1.00, 0.30)
    box = np.array([0.15, 0.05, 0.80, 1.00], dtype=np.float32)

    mat = compute_avatar_model_matrix(pose, box, metrics, vw, vh, mode="body", scale_margin=1.0)
    sc = float(mat[0, 0])
    # Ojos ocupan 0.14 * vw (~1.27 m mundo): escala real debe rondar 1.27 / ref_eye_dist (> 10),
    # nunca encogerse por el torso diminuto (0.04) del borde inferior.
    expected_eye_sc = (0.14 * vw) / metrics.ref_eye_dist
    assert sc >= 0.80 * expected_eye_sc

    # La cara del avatar debe quedar centrada en el rostro detectado (y ~ 0.46), no en el borde inferior.
    face_y_world = sc * metrics.face_center_y + float(mat[1, 3])
    expected_face_y = (0.5 - (0.50 * 2.0 + 0.44 * 2.4) / 4.4) * vh
    assert face_y_world == pytest.approx(expected_face_y, abs=0.10)


def test_deep_crouch_uses_head_reference_floor_and_face_only_tracks(tmp_path: Path) -> None:
    glb = ensure_default_mannequin(cache_dir=tmp_path)
    metrics = measure_avatar_metrics(load_glb_avatar(glb))
    _, _, vw, vh = make_video_camera(480, 854)

    # Agachado compacto (torso colapsado a 4 % de altura), pero cabeza claramente visible.
    pose = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose[NOSE] = (0.50, 0.56, 0.90)
    pose[LEFT_EYE] = (0.54, 0.54, 0.90)
    pose[RIGHT_EYE] = (0.46, 0.54, 0.90)
    pose[LEFT_EAR] = (0.59, 0.56, 0.82)
    pose[RIGHT_EAR] = (0.41, 0.56, 0.82)
    pose[LEFT_SHOULDER] = (0.62, 0.59, 0.55)
    pose[RIGHT_SHOULDER] = (0.38, 0.59, 0.55)
    pose[LEFT_HIP] = (0.58, 0.63, 0.35)
    pose[RIGHT_HIP] = (0.42, 0.63, 0.35)
    box = np.array([0.25, 0.45, 0.75, 0.80], dtype=np.float32)

    mat = compute_avatar_model_matrix(pose, box, metrics, vw, vh, mode="body", scale_margin=1.0)
    expected_head_sc = (0.08 * vw) / metrics.ref_eye_dist
    assert float(mat[0, 0]) >= 0.78 * expected_head_sc

    # Primer plano sin hombros: `pose_adapter` sintetiza hombros para mantener vivo el giro facial.
    pose_face_only = np.zeros((1, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose_face_only[0, NOSE] = (0.50, 0.50, 0.95)
    pose_face_only[0, LEFT_EYE] = (0.58, 0.44, 0.95)
    pose_face_only[0, RIGHT_EYE] = (0.42, 0.44, 0.95)
    tr = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=1,
        pose_2d=pose_face_only,
        boxes=np.array([[0.2, 0.1, 0.8, 0.9]], dtype=np.float32),
        mouth_open=np.zeros((1,), dtype=np.float32),
        valid=np.array([True]),
    )
    tf = track_frame_to_tracking_frame(tr, 0, fps=30.0, image_aspect=16.0 / 9.0)
    assert tf.pose_detected is True
    assert tf.face_detected is True

    # Primer plano con hombros/caderas comprimidos al borde inferior (y=0.95..1.00):
    # no debe inclinar el tronco ni desplazar la cabeza fuera del rostro.
    pose_cu = pose_face_only.copy()
    pose_cu[0, LEFT_SHOULDER] = (0.72, 0.95, 0.65)
    pose_cu[0, RIGHT_SHOULDER] = (0.35, 0.95, 0.65)
    pose_cu[0, LEFT_HIP] = (0.85, 1.00, 0.40)
    pose_cu[0, RIGHT_HIP] = (0.55, 1.00, 0.40)
    tr_cu = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=1,
        pose_2d=pose_cu,
        boxes=np.array([[0.15, 0.05, 0.85, 1.00]], dtype=np.float32),
        mouth_open=np.zeros((1,), dtype=np.float32),
        valid=np.array([True]),
    )
    tf_cu = track_frame_to_tracking_frame(tr_cu, 0, fps=30.0, image_aspect=16.0 / 9.0)
    assert tf_cu.pose_detected is True
    assert tf_cu.posture.hips_visible is False
    assert abs(tf_cu.posture.hip_roll_deg) < 1.0


def test_anime_caped_closeup_low_conf_face_is_detected_and_scaled(tmp_path: Path) -> None:
    """Rostro anime con hombros tapados por capa (conf 0.28..0.38, tipo Piccolo en prueba_07)."""
    glb = ensure_default_mannequin(cache_dir=tmp_path)
    metrics = measure_avatar_metrics(load_glb_avatar(glb))
    _, _, vw, vh = make_video_camera(854, 480)

    pose = np.zeros((1, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    pose[0, NOSE] = (0.56, 0.40, 0.36)
    pose[0, LEFT_EYE] = (0.60, 0.31, 0.35)
    pose[0, RIGHT_EYE] = (0.51, 0.30, 0.33)
    # Hombros ocultos bajo capa blanca (conf < 0.20)
    pose[0, LEFT_SHOULDER] = (0.77, 0.25, 0.16)
    pose[0, RIGHT_SHOULDER] = (0.34, 0.34, 0.07)

    tr = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=1,
        pose_2d=pose,
        boxes=np.array([[0.45, 0.25, 0.65, 0.45]], dtype=np.float32),
        mouth_open=np.zeros((1,), dtype=np.float32),
        valid=np.array([True]),
    )
    tf = track_frame_to_tracking_frame(tr, 0, fps=30.0, image_aspect=16.0 / 9.0)
    assert tf.pose_detected is True
    assert tf.face_detected is True

    mat = compute_avatar_model_matrix(pose[0], tr.boxes[0], metrics, vw, vh, mode="body", scale_margin=1.0)
    # Ojos ocupan 0.09 * vw: escala debe reflejar primer plano facial, no 0.17 de caja.
    expected_sc = (0.09 * vw) / metrics.ref_eye_dist
    assert float(mat[0, 0]) >= 0.80 * expected_sc


def test_continuous_360_yaw_covers_profile_to_back_without_dead_zone() -> None:
    """Giro continuo 0° -> 90° -> 135° -> 175° sin quedarse atascado en 78°."""
    n = 16
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    valid = np.ones((n,), dtype=np.bool_)
    aspect = 16.0 / 9.0
    for i in range(n):
        ang = math.radians(i * (170.0 / (n - 1)))
        sh_half_u = 0.09 * math.cos(ang)
        pose[i, LEFT_SHOULDER] = (0.50 + sh_half_u, 0.35, 0.85)
        pose[i, RIGHT_SHOULDER] = (0.50 - sh_half_u, 0.35, 0.85)
        pose[i, LEFT_HIP] = (0.50 + 0.7 * sh_half_u, 0.65, 0.80)
        pose[i, RIGHT_HIP] = (0.50 - 0.7 * sh_half_u, 0.65, 0.80)
        # Nariz visible de frente y 3/4, desplazándose a la izquierda (giro +yaw).
        if math.degrees(ang) < 105.0:
            pose[i, NOSE] = (0.50 - 0.05 * math.sin(ang), 0.24, 0.80 if ang < 1.2 else 0.35)

    tr = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=n,
        pose_2d=pose,
        boxes=np.tile(np.array([0.3, 0.15, 0.7, 0.9], dtype=np.float32), (n, 1)),
        mouth_open=np.zeros((n,), dtype=np.float32),
        valid=valid,
    )
    yaws = compute_shot_yaw_series(tr, aspect, radius=1)
    assert abs(float(yaws[0])) < 15.0
    # Punto intermedio ~125° debe cruzar claramente la zona 95°..155° (antes atascada en 78°).
    assert 95.0 <= float(yaws[11]) <= 155.0
    assert abs(float(yaws[-1])) >= 150.0


def test_unswap_crossed_arms_repairs_brief_left_right_swap() -> None:
    pose = np.zeros((4, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    valid = np.ones((4,), dtype=np.bool_)
    for i in range(4):
        pose[i, LEFT_WRIST] = (0.65, 0.55, 0.70)
        pose[i, RIGHT_WRIST] = (0.35, 0.55, 0.70)
    # Intercambio accidental en frame 2.
    pose[2, LEFT_WRIST] = (0.36, 0.55, 0.65)
    pose[2, RIGHT_WRIST] = (0.64, 0.55, 0.65)
    fixed = _unswap_crossed_arms(pose, valid)
    assert float(fixed[2, LEFT_WRIST, 0]) > 0.60
    assert float(fixed[2, RIGHT_WRIST, 0]) < 0.40


def test_spatial_grid_scene_cut_detects_same_palette_reverse_angle() -> None:
    """Dos frames con los mismos colores invertidos izquierda<->derecha deben puntuar alto."""
    h, w = 90, 160
    a = np.zeros((h, w, 3), dtype=np.uint8)
    a[:, : w // 2] = (230, 190, 40)
    a[:, w // 2 :] = (30, 80, 210)
    b = a[:, ::-1].copy()
    score = frame_cut_score(_frame_signature(a), _frame_signature(b))
    assert score > 0.55


def test_anatomical_arm_unswap_repairs_crossed_elbows_and_preserves_valid_cross() -> None:
    aspect = 640.0 / 352.0
    boxes = np.tile(np.array([0.35, 0.20, 0.70, 0.90], dtype=np.float32), (5, 1))
    valid = np.ones((5,), dtype=np.bool_)
    pose = np.zeros((5, POSE_LANDMARK_COUNT, 3), dtype=np.float32)

    # Frame 0: caso `prueba_10 f=180` (codos y muñecas intercambiados a través del pecho).
    pose[0, LEFT_SHOULDER] = (0.565, 0.350, 0.60)
    pose[0, RIGHT_SHOULDER] = (0.474, 0.348, 0.60)
    pose[0, LEFT_HIP] = (0.557, 0.579, 0.60)
    pose[0, RIGHT_HIP] = (0.500, 0.579, 0.60)
    pose[0, LEFT_ELBOW] = (0.448, 0.429, 0.55)
    pose[0, RIGHT_ELBOW] = (0.615, 0.453, 0.55)
    pose[0, LEFT_WRIST] = (0.420, 0.481, 0.52)
    pose[0, RIGHT_WRIST] = (0.601, 0.497, 0.50)

    # Frame 1: caso `prueba_08 f=150` (solo codos intercambiados; muñecas ya en su lado).
    pose[1, LEFT_SHOULDER] = (0.621, 0.273, 0.65)
    pose[1, RIGHT_SHOULDER] = (0.501, 0.289, 0.70)
    pose[1, LEFT_HIP] = (0.609, 0.638, 0.69)
    pose[1, RIGHT_HIP] = (0.536, 0.649, 0.71)
    pose[1, LEFT_ELBOW] = (0.434, 0.333, 0.60)
    pose[1, RIGHT_ELBOW] = (0.703, 0.395, 0.83)
    pose[1, LEFT_WRIST] = (0.715, 0.560, 0.80)
    pose[1, RIGHT_WRIST] = (0.419, 0.305, 0.60)

    # Frame 2: caso `prueba_10 f=1491` (codos bien, muñecas estiradas cruzando al codo contrario).
    pose[2, LEFT_SHOULDER] = (0.612, 0.395, 0.55)
    pose[2, RIGHT_SHOULDER] = (0.507, 0.384, 0.55)
    pose[2, LEFT_HIP] = (0.587, 0.626, 0.55)
    pose[2, RIGHT_HIP] = (0.516, 0.624, 0.55)
    pose[2, LEFT_ELBOW] = (0.637, 0.522, 0.55)
    pose[2, RIGHT_ELBOW] = (0.465, 0.484, 0.55)
    pose[2, LEFT_WRIST] = (0.461, 0.520, 0.45)
    pose[2, RIGHT_WRIST] = (0.623, 0.549, 0.45)

    # Frame 3: manos muy juntas al frente con micro-cruce L<->R.
    pose[3, LEFT_SHOULDER] = (0.56, 0.35, 0.70)
    pose[3, RIGHT_SHOULDER] = (0.44, 0.35, 0.70)
    pose[3, LEFT_HIP] = (0.54, 0.60, 0.70)
    pose[3, RIGHT_HIP] = (0.46, 0.60, 0.70)
    pose[3, LEFT_ELBOW] = (0.58, 0.48, 0.65)
    pose[3, RIGHT_ELBOW] = (0.42, 0.48, 0.65)
    pose[3, LEFT_WRIST] = (0.49, 0.47, 0.60)
    pose[3, RIGHT_WRIST] = (0.51, 0.47, 0.60)

    # Frame 4: cruce de brazos legítimo en X (antebrazos de longitud normal, manos separadas).
    pose[4, LEFT_SHOULDER] = (0.56, 0.35, 0.70)
    pose[4, RIGHT_SHOULDER] = (0.44, 0.35, 0.70)
    pose[4, LEFT_HIP] = (0.54, 0.60, 0.70)
    pose[4, RIGHT_HIP] = (0.46, 0.60, 0.70)
    pose[4, LEFT_ELBOW] = (0.56, 0.49, 0.65)
    pose[4, RIGHT_ELBOW] = (0.44, 0.49, 0.65)
    pose[4, LEFT_WRIST] = (0.46, 0.45, 0.60)
    pose[4, RIGHT_WRIST] = (0.54, 0.45, 0.60)

    fixed = _fix_anatomical_arm_swaps(pose, boxes, valid, image_aspect=aspect)
    # Frame 0: ambos codos y muñecas desintercambiados.
    assert float(fixed[0, LEFT_ELBOW, 0]) > float(fixed[0, RIGHT_ELBOW, 0])
    assert float(fixed[0, LEFT_WRIST, 0]) > float(fixed[0, RIGHT_WRIST, 0])
    # Frame 1: solo codos reparados; muñecas siguen en su lado.
    assert float(fixed[1, LEFT_ELBOW, 0]) > float(fixed[1, RIGHT_ELBOW, 0])
    assert float(fixed[1, LEFT_WRIST, 0]) > 0.70 and float(fixed[1, RIGHT_WRIST, 0]) < 0.45
    # Frame 2: muñecas sobreestiradas corregidas hacia sus codos.
    assert float(fixed[2, LEFT_WRIST, 0]) > 0.60 and float(fixed[2, RIGHT_WRIST, 0]) < 0.50
    # Frame 3: micro-cruce de manos juntas descruzado.
    assert float(fixed[3, LEFT_WRIST, 0]) >= float(fixed[3, RIGHT_WRIST, 0])
    # Frame 4: cruce legítimo en X preservado.
    assert float(fixed[4, LEFT_WRIST, 0]) == pytest.approx(0.46)
    assert float(fixed[4, RIGHT_WRIST, 0]) == pytest.approx(0.54)


def test_unswap_crossed_arms_does_not_latch_after_real_spin_and_mirror_blip_heals() -> None:
    # Un giro real (espalda -> frente permanente) nunca debe quedar bloqueado al revés.
    n = 12
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    valid = np.ones((n,), dtype=np.bool_)
    for i in range(4):
        pose[i, LEFT_ELBOW] = (0.35, 0.48, 0.70)
        pose[i, RIGHT_ELBOW] = (0.65, 0.48, 0.70)
    for i in range(4, n):
        pose[i, LEFT_ELBOW] = (0.65, 0.48, 0.70)
        pose[i, RIGHT_ELBOW] = (0.35, 0.48, 0.70)
    out = _unswap_crossed_arms(pose, valid)
    assert float(out[8, LEFT_ELBOW, 0]) == pytest.approx(0.65)
    assert float(out[8, RIGHT_ELBOW, 0]) == pytest.approx(0.35)

    # Un espejado aislado de cuerpo entero de 3 frames (p. ej. armadura) sí se repara.
    pose_m = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    for i in range(n):
        pose_m[i, LEFT_SHOULDER] = (0.58, 0.35, 0.75)
        pose_m[i, RIGHT_SHOULDER] = (0.42, 0.35, 0.75)
        pose_m[i, LEFT_ELBOW] = (0.64, 0.48, 0.70)
        pose_m[i, RIGHT_ELBOW] = (0.36, 0.48, 0.70)
    for i in (5, 6, 7):
        pose_m[i, LEFT_SHOULDER] = (0.42, 0.35, 0.70)
        pose_m[i, RIGHT_SHOULDER] = (0.58, 0.35, 0.70)
        pose_m[i, LEFT_ELBOW] = (0.36, 0.48, 0.65)
        pose_m[i, RIGHT_ELBOW] = (0.64, 0.48, 0.65)
    healed = _fix_brief_whole_body_mirror_flips(pose_m, valid)
    assert float(healed[6, LEFT_SHOULDER, 0]) > 0.55
    assert float(healed[6, LEFT_ELBOW, 0]) > 0.60


def test_pose_depth_sampling_persistence_and_forward_vs_backward_arm_lifting(tmp_path: Path) -> None:
    # Mapa de profundidad sintético: fondo lejano=2, torso=12, mano izq cerca=16, mano der atrás=9.
    dmap = np.full((100, 100), 2.0, dtype=np.float32)
    dmap[25:75, 35:65] = 12.0  # Torso
    dmap[45:60, 62:74] = 16.0  # Mano izquierda adelantada hacia cámara
    dmap[45:60, 26:38] = 9.0   # Mano derecha recogida hacia atrás

    pose = np.zeros((3, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    for i in range(3):
        pose[i, NOSE] = (0.50, 0.25, 0.90)
        pose[i, LEFT_SHOULDER] = (0.58, 0.35, 0.85)
        pose[i, RIGHT_SHOULDER] = (0.42, 0.35, 0.85)
        pose[i, LEFT_HIP] = (0.55, 0.62, 0.80)
        pose[i, RIGHT_HIP] = (0.45, 0.62, 0.80)
        # Ambos brazos acortados en 2D igual (codo y muñeca cerca del hombro) para aislar el signo Z.
        pose[i, LEFT_ELBOW] = (0.65, 0.44, 0.80)
        pose[i, LEFT_WRIST] = (0.68, 0.52, 0.80)
        pose[i, RIGHT_ELBOW] = (0.35, 0.44, 0.80)
        pose[i, RIGHT_WRIST] = (0.32, 0.52, 0.80)

    rel, ok = sample_relative_pose_depth(dmap, pose[0], (0, 0, 100, 100), 100, 100)
    assert bool(ok[LEFT_WRIST]) and bool(ok[RIGHT_WRIST])
    assert float(rel[LEFT_WRIST]) > 0.20   # Más cerca que hombros
    assert float(rel[RIGHT_WRIST]) < -0.15  # Más lejos que hombros

    # Interpolar frame intermedio (stride=2).
    depth_seq = np.zeros((3, POSE_LANDMARK_COUNT), dtype=np.float32)
    sampled_seq = np.zeros((3, POSE_LANDMARK_COUNT), dtype=np.bool_)
    depth_seq[0] = rel
    depth_seq[2] = rel
    sampled_seq[0] = ok
    sampled_seq[2] = ok
    smooth_d = _interpolate_and_smooth_depth(depth_seq, sampled_seq, np.ones((3,), dtype=np.bool_), radius=1)
    assert float(smooth_d[1, LEFT_WRIST]) > 0.20
    assert float(smooth_d[1, RIGHT_WRIST]) < -0.15

    # Persistencia de `pose_depth` en VideoJob y levantamiento 3D diferenciado adelante vs atrás.
    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=3,
        pose_2d=pose,
        boxes=np.tile(np.array([0.25, 0.15, 0.75, 0.90], dtype=np.float32), (3, 1)),
        mouth_open=np.zeros((3,), dtype=np.float32),
        valid=np.ones((3,), dtype=np.bool_),
        pose_depth=smooth_d,
    )
    job = VideoJob(tmp_path / "job_depth")
    job.save_track(track)
    loaded = job.load_track(0, 0)
    assert loaded is not None and loaded.pose_depth is not None
    assert np.allclose(loaded.pose_depth, smooth_d, atol=1e-5)

    tf = track_frame_to_tracking_frame(loaded, 1, fps=30.0, image_aspect=16.0 / 9.0)
    # En MediaPipe world: -Z es hacia cámara (brazo izq adelante), +Z es detrás (brazo der atrás).
    assert float(tf.pose_world[LEFT_WRIST, 2]) < -0.10
    assert float(tf.pose_world[RIGHT_WRIST, 2]) > 0.08


def test_back_facing_turn_rotates_body_and_head_together_without_owl_neck() -> None:
    """Al darse la vuelta (incluso con `nose` predicha en nuca), cuerpo y cabeza miran atrás."""
    from curituber.core.math3d import quat_mul, quat_rotate_vec

    n = 10
    pose = np.zeros((n, POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    valid = np.ones((n,), dtype=np.bool_)
    aspect = 16.0 / 9.0

    # Primeros 5 frames de frente para fijar proporciones de referencia del personaje.
    for i in range(5):
        pose[i, NOSE] = (0.50, 0.24, 0.85)
        pose[i, LEFT_EYE] = (0.52, 0.22, 0.85)
        pose[i, RIGHT_EYE] = (0.48, 0.22, 0.85)
        pose[i, LEFT_EAR] = (0.54, 0.24, 0.80)
        pose[i, RIGHT_EAR] = (0.46, 0.24, 0.80)
        pose[i, LEFT_SHOULDER] = (0.58, 0.36, 0.85)
        pose[i, RIGHT_SHOULDER] = (0.42, 0.36, 0.85)
        pose[i, LEFT_HIP] = (0.55, 0.64, 0.85)
        pose[i, RIGHT_HIP] = (0.45, 0.64, 0.85)

    # Últimos 5 frames completamente de espaldas (con nariz alucinada en la nuca a conf 0.72).
    for i in range(5, n):
        pose[i, NOSE] = (0.50, 0.24, 0.72)
        pose[i, LEFT_EYE] = (0.48, 0.22, 0.68)
        pose[i, RIGHT_EYE] = (0.52, 0.22, 0.68)
        pose[i, LEFT_EAR] = (0.46, 0.24, 0.74)
        pose[i, RIGHT_EAR] = (0.54, 0.24, 0.74)
        pose[i, LEFT_SHOULDER] = (0.42, 0.36, 0.85)
        pose[i, RIGHT_SHOULDER] = (0.58, 0.36, 0.85)
        pose[i, LEFT_HIP] = (0.45, 0.64, 0.85)
        pose[i, RIGHT_HIP] = (0.55, 0.64, 0.85)

    tr = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=n,
        pose_2d=pose,
        boxes=np.tile(np.array([0.30, 0.15, 0.70, 0.90], dtype=np.float32), (n, 1)),
        mouth_open=np.zeros((n,), dtype=np.float32),
        valid=valid,
    )
    yaws = compute_shot_yaw_series(tr, aspect, radius=1)
    assert abs(float(yaws[9])) >= 165.0

    tf_back = track_frame_to_tracking_frame(
        tr, 9, fps=30.0, image_aspect=aspect, override_yaw_deg=float(yaws[9])
    )
    assert tf_back.face_detected is False
    assert tf_back.face_pose_confidence == 0.0

    # Verificar orientación mundial de la cabeza tras pasar por HumanoidRetargeter: debe mirar -Z (atrás).
    av_pose = HumanoidRetargeter().solve(tf_back)
    q_world = av_pose.local_rotations["hips"]
    for bone in ("spine", "chest", "neck", "head"):
        q_world = quat_mul(q_world, av_pose.local_rotations[bone])
    head_fwd = quat_rotate_vec(q_world, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert float(head_fwd[2]) < -0.85

    # Giro moderado hacia la izquierda de pantalla (+40° body_yaw): cabeza gira en el MISMO sentido (-X).
    tf_turn = track_frame_to_tracking_frame(
        tr, 0, fps=30.0, image_aspect=aspect, override_yaw_deg=40.0
    )
    assert float(tf_turn.head_euler_deg[1]) < -25.0
    av_turn = HumanoidRetargeter().solve(tf_turn)
    q_turn = av_turn.local_rotations["hips"]
    for bone in ("spine", "chest", "neck", "head"):
        q_turn = quat_mul(q_turn, av_turn.local_rotations[bone])
    turn_fwd = quat_rotate_vec(q_turn, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert float(turn_fwd[0]) < -0.45
