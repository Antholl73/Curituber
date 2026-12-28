"""Pruebas unitarias de segmentación SAM 2.1 Tiny ONNX y selector multi-personaje (Hito 6.2)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from curituber.app.video_picker_model import (
    AvatarOption,
    VideoPickerModel,
    parse_cli_target_specs,
)
from curituber.video.contracts import PointPrompt, Shot, TargetSpec
from curituber.video.contracts import prompts_signature as contracts_prompts_signature
from curituber.video.io import FfmpegVideoWriter
from curituber.video.job import VideoJob
from curituber.video.masks import load_mask_sequence
from curituber.video.segmentation import (
    Sam21VideoSegmenter,
    _fill_masks_optical_flow,
    prompts_signature,
    sam21_models_present,
)


def test_video_picker_model_multi_character_and_shot_navigation(tmp_path: Path) -> None:
    av1 = AvatarOption("hero", tmp_path / "hero.glb")
    av2 = AvatarOption("sidekick", tmp_path / "sidekick.glb")
    shots = [Shot(0, 0, 30), Shot(1, 30, 75)]
    model = VideoPickerModel(shots, [av1, av2], default_mode="body")

    # Plano 0: personaje #1 en frame 5 con 1 clic positivo y 1 negativo.
    model.step_frame(5)
    assert model.frame_index == 5
    model.add_point(0.30, 0.50, positive=True)
    model.add_point(0.70, 0.50, positive=False)
    assert model.active_target is not None
    assert len(model.active_target.prompts) == 2

    # Añadir personaje #2 (debe ciclar al segundo avatar automáticamente) y ponerlo en modo cabeza.
    t2 = model.add_target()
    assert model.avatar_for(t2) == av2
    model.toggle_mode()
    model.add_point(0.72, 0.45, positive=True)

    # Cambiar a plano 1 y añadir un personaje con el avatar #1.
    model.next_shot()
    assert model.current_shot.index == 1
    assert model.frame_index == 30
    model.add_point(0.50, 0.60, positive=True)
    model.set_avatar_slot(1)

    total, covered = model.summary_counts()
    assert total == 3
    assert covered == 2

    specs = model.build_targets()
    assert len(specs) == 3
    assert specs[0].shot_index == 0 and specs[0].target_id == 0 and specs[0].mode == "body"
    assert specs[0].init_frame == 5 and len(specs[0].prompts) == 2
    assert specs[1].shot_index == 0 and specs[1].target_id == 1 and specs[1].mode == "head"
    assert specs[1].avatar_glb == av2.glb_path
    assert specs[2].shot_index == 1 and specs[2].target_id == 0 and specs[2].init_frame == 30

    # Deshacer deja 0 clics en plano 1 -> ya no se exporta en build_targets().
    assert model.undo_point() is True
    assert len(model.build_targets()) == 2

    # Recargar `initial_targets` restaura la selección anterior.
    reloaded = VideoPickerModel(shots, [av1, av2], initial_targets=specs)
    assert len(reloaded.build_targets()) == 3

    # Buscar frame global o avanzar con <- / -> cruza planos automáticamente.
    model.seek_frame(28)
    assert model.shot_pos == 0 and model.frame_index == 28
    model.step_frame(5)
    assert model.shot_pos == 1 and model.frame_index == 33
    model.step_frame(-5)
    assert model.shot_pos == 0 and model.frame_index == 28


def test_picker_canvas_layout_exposes_timeline_and_clickable_buttons(tmp_path: Path) -> None:
    from curituber.app.video_picker import _compose_picker_canvas, _initial_win_size

    shots = [Shot(0, 0, 30), Shot(1, 30, 90)]
    avs = [AvatarOption("hero", tmp_path / "hero.glb")]
    model = VideoPickerModel(shots, avs)
    model.seek_frame(45)
    model.add_point(0.5, 0.5, positive=True)

    win_size = _initial_win_size(854, 480)
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    canvas, layout = _compose_picker_canvas(frame, model, {}, win_size, fps=24.0)
    assert canvas.shape[:2] == (win_size[1], win_size[0])
    # El video no queda solapado por la barra superior ni la barra inferior de timeline/botones.
    vx, vy, vw, vh = layout.video_rect
    tx, ty, tw, th = layout.timeline_rect
    assert vy >= 58 and (vy + vh) <= ty
    assert tw > 200 and th > 10
    btn_names = [name for name, _ in layout.buttons]
    for required in ("play", "prev_shot", "next_shot", "add_target", "confirm"):
        assert required in btn_names


def test_parse_cli_target_specs_supports_multi_target_neg_points_and_modes(tmp_path: Path) -> None:
    glb1 = tmp_path / "a.glb"
    glb2 = tmp_path / "b.glb"
    glb1.write_bytes(b"glb")
    glb2.write_bytes(b"glb")
    shots = [Shot(0, 0, 40), Shot(1, 40, 80)]

    parsed = parse_cli_target_specs(
        [
            "0:0.25,0.50;-0.75,0.50@10",
            f"0:0.75,0.48:head:{glb2}",
            "1:0.50,0.55:body",
        ],
        shots,
        glb1,
    )
    assert len(parsed) == 3
    assert parsed[0].shot_index == 0 and parsed[0].target_id == 0 and parsed[0].init_frame == 10
    assert parsed[0].prompts == (PointPrompt(0.25, 0.50, True), PointPrompt(0.75, 0.50, False))
    assert parsed[1].shot_index == 0 and parsed[1].target_id == 1 and parsed[1].mode == "head"
    assert parsed[1].avatar_glb == glb2.resolve()
    assert parsed[2].shot_index == 1 and parsed[2].target_id == 0 and parsed[2].init_frame == 40

    with pytest.raises(ValueError):
        parse_cli_target_specs(["9:0.5,0.5"], shots, glb1)
    with pytest.raises(ValueError):
        parse_cli_target_specs(["0:-0.5,0.5"], shots, glb1)


def test_mask_signature_consistency_and_job_matching(tmp_path: Path) -> None:
    shot = Shot(0, 0, 20)
    tgt = TargetSpec(
        target_id=0,
        shot_index=0,
        avatar_glb=tmp_path / "a.glb",
        prompts=(PointPrompt(0.3, 0.5, True),),
        init_frame=4,
    )
    sig_seg = prompts_signature(tgt, shot)
    sig_pipe = contracts_prompts_signature(tgt, shot)
    assert sig_seg == sig_pipe

    job = VideoJob(tmp_path / "job")
    job.ensure_dirs()
    assert job.mask_matches(0, 0, sig_seg) is False
    np.savez_compressed(
        job.mask_path(0, 0),
        masks=np.zeros((20, 16, 16), dtype=np.uint8),
        prompts_sig=np.array(sig_seg),
    )
    assert job.mask_matches(0, 0, sig_seg) is True
    assert job.mask_matches(0, 0, "otro_hash") is False


def test_optical_flow_mask_fill_tracks_moving_object_smoothly() -> None:
    """Relleno por flujo óptico entre keyframes 0 y 6 sigue un disco en movimiento lateral."""
    h, w, n = 96, 128, 7
    grays: list[np.ndarray] = []
    gt_masks = np.zeros((n, h, w), dtype=np.uint8)
    for i in range(n):
        img = np.full((h, w), 30, dtype=np.uint8)
        cx = 36 + i * 7
        cy = 48
        cv2.circle(img, (cx, cy), 18, 220, -1)
        grays.append(img)
        cv2.circle(gt_masks[i], (cx, cy), 18, 255, -1)

    masks = np.zeros((n, h, w), dtype=np.uint8)
    scores = np.zeros((n,), dtype=np.float32)
    masks[0] = gt_masks[0]
    masks[6] = gt_masks[6]
    scores[0] = 0.95
    scores[6] = 0.95

    _fill_masks_optical_flow(grays, masks, scores, [0, 6])
    # En el frame central (3), el disco desplazado debe coincidir con IoU alta (> 0.70).
    pred = masks[3] > 0
    gt = gt_masks[3] > 0
    iou = float((pred & gt).sum()) / max(1.0, float((pred | gt).sum()))
    assert iou > 0.70


@pytest.mark.skipif(not sam21_models_present(), reason="Modelos SAM 2.1 Tiny ONNX no descargados")
def test_sam21_onnx_tracks_two_distinct_moving_objects_bidirectionally(tmp_path: Path) -> None:
    """Prueba real con SAM 2.1 Tiny ONNX: dos figuras moviéndose en direcciones opuestas."""
    vid = tmp_path / "two_objs.mp4"
    w, h, n = 256, 192, 6
    with FfmpegVideoWriter(vid, w, h, 24.0) as writer:
        for i in range(n):
            frame = np.full((h, w, 3), (28, 32, 38), dtype=np.uint8)
            # Objeto 0 (izquierda, rojo) se mueve hacia abajo-derecha.
            cv2.rectangle(frame, (30 + i * 5, 45 + i * 3), (85 + i * 5, 135 + i * 3), (220, 50, 50), -1)
            # Objeto 1 (derecha, azul) se mueve hacia arriba-izquierda.
            cv2.rectangle(frame, (175 - i * 4, 55 - i * 2), (225 - i * 4, 150 - i * 2), (40, 120, 230), -1)
            writer.write_rgb(frame)

    shot = Shot(0, 0, n)
    # Inicializar objeto 0 en frame 0 (propagación adelante) y objeto 1 en frame 3 (bidireccional!).
    targets = [
        TargetSpec(
            target_id=0,
            shot_index=0,
            avatar_glb=tmp_path / "a.glb",
            prompts=(PointPrompt(58 / w, 90 / h, True),),
            init_frame=0,
        ),
        TargetSpec(
            target_id=1,
            shot_index=0,
            avatar_glb=tmp_path / "b.glb",
            prompts=(PointPrompt((200 - 12) / w, (102 - 6) / h, True),),
            init_frame=3,
        ),
    ]

    with Sam21VideoSegmenter(prefer_gpu=False) as seg:
        out = seg.track_shot(vid, shot, targets, tmp_path / "masks", stride=2)

    assert set(out.keys()) == {0, 1}
    m0 = load_mask_sequence(out[0]).to_array()  # type: ignore[union-attr]
    m1 = load_mask_sequence(out[1]).to_array()  # type: ignore[union-attr]
    assert m0.shape == (n, h, w) and m1.shape == (n, h, w)

    # En todos los frames ambas máscaras existen, no se solapan y se mantienen en su lado.
    for i in range(n):
        ys0, xs0 = np.where(m0[i] > 0)
        ys1, xs1 = np.where(m1[i] > 0)
        assert xs0.size > 1500 and xs1.size > 1500
        assert float(xs0.mean()) < w * 0.48
        assert float(xs1.mean()) > w * 0.55
        overlap = int(((m0[i] > 0) & (m1[i] > 0)).sum())
        assert overlap < 100
