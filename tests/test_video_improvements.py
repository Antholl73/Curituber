"""Pruebas de las mejoras del pipeline de video: RAM, cachés, velocidad, progreso y GPU."""

from __future__ import annotations

from pathlib import Path
import sys
import threading

import cv2
import numpy as np
import pytest

from curituber.app.gpu_setup import GpuStatus
from curituber.app.progress_ui import StageProgressPrinter, format_duration
from curituber.app.video_picker_model import AvatarOption, VideoPickerModel
from curituber.video.contracts import (
    PointPrompt,
    ProgressEvent,
    Shot,
    TargetSpec,
    VideoCancelled,
    clip_shots,
    mask_signature,
    prompts_signature,
    track_signature,
)
from curituber.video.io import FfmpegVideoWriter, FramePrefetcher, VideoFrameReader
from curituber.video.job import VideoJob
from curituber.video.lighting import composite_avatar_rgba, composite_avatar_rgba_inplace
from curituber.video.masks import PackedMaskSequence, load_mask_sequence, save_mask_npz
from curituber.video.segmentation import sam21_models_present


def _random_masks(n: int, h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((n, h, w), dtype=np.uint8)
    for i in range(n):
        cx, cy = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))
        cv2.circle(out[i], (cx, cy), int(rng.integers(4, 20)), 255, -1)
    return out


def test_packed_masks_roundtrip_and_legacy_npz(tmp_path: Path) -> None:
    arr = _random_masks(7, 33, 61)  # Ancho no múltiplo de 8
    seq = PackedMaskSequence.from_array(arr)
    assert seq.shape == (7, 33, 61)
    assert seq.nbytes < arr.nbytes // 7
    assert np.array_equal(seq.to_array(), arr)
    assert all(np.array_equal(seq[i], arr[i]) for i in range(7))
    assert seq.any() and seq.frame_any(0)

    new_fmt = tmp_path / "nuevo.npz"
    save_mask_npz(new_fmt, seq, prompts_sig=np.array("abc"))
    legacy = tmp_path / "antiguo.npz"
    np.savez_compressed(legacy, masks=arr)
    for path in (new_fmt, legacy):
        loaded = load_mask_sequence(path)
        assert loaded is not None and np.array_equal(loaded.to_array(), arr)
    assert load_mask_sequence(tmp_path / "no_existe.npz") is None


def test_union_and_dilation_packed_match_dense(tmp_path: Path) -> None:
    from curituber.video.inpaint import dilate_inpaint_masks, merge_union_masks

    m0, m1 = _random_masks(5, 64, 90, 1), _random_masks(5, 64, 90, 2)
    p0, p1 = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez_compressed(p0, masks=m0)  # Formato antiguo
    save_mask_npz(p1, PackedMaskSequence.from_array(m1))  # Formato nuevo
    union = merge_union_masks([p0, p1], 5)
    assert union is not None
    dense_union = np.maximum(m0, m1)
    assert np.array_equal(union.to_array(), dense_union)
    dil_packed = dilate_inpaint_masks(union, height=64)
    dil_dense = dilate_inpaint_masks(dense_union, height=64)
    assert isinstance(dil_packed, PackedMaskSequence)
    assert np.array_equal(dil_packed.to_array(), dil_dense)


def test_roi_composite_is_byte_identical_to_full_frame() -> None:
    rng = np.random.default_rng(3)
    h, w = 120, 160
    bg = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    orig = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    avatar = np.zeros((h, w, 4), dtype=np.uint8)
    avatar[30:90, 50:100, :3] = rng.integers(0, 256, (60, 50, 3), dtype=np.uint8)
    avatar[30:90, 50:100, 3] = rng.integers(0, 256, (60, 50), dtype=np.uint8)
    occ_small = np.zeros((60, 80), dtype=np.uint8)
    occ_small[5:20, 2:30] = 200  # Oclusión que sale de la caja del avatar
    gain = np.array([1.05, 0.97, 0.9], dtype=np.float32)
    lift = np.array([2.0, 1.0, -1.0], dtype=np.float32)

    for occ, org in ((None, None), (occ_small, None), (occ_small, orig)):
        full = bg.copy()
        composite_avatar_rgba(
            full, avatar, full, fg_occlusion_mask=occ, orig_rgb=org, tint_gain=gain, shadow_lift=lift
        )
        roi = bg.copy()
        composite_avatar_rgba_inplace(
            roi, avatar, fg_occlusion_mask=occ, orig_rgb=org, tint_gain=gain, shadow_lift=lift
        )
        assert np.array_equal(full, roi)

    empty = bg.copy()
    composite_avatar_rgba_inplace(empty, np.zeros_like(avatar), tint_gain=gain, shadow_lift=lift)
    assert np.array_equal(empty, bg)


def test_writer_abort_removes_partial_file_and_prefetcher_matches_reader(tmp_path: Path) -> None:
    vid = tmp_path / "ok.mp4"
    with FfmpegVideoWriter(vid, 64, 48, 24.0) as writer:
        for i in range(6):
            writer.write_rgb(np.full((48, 64, 3), i * 30, dtype=np.uint8))
    with VideoFrameReader(vid) as reader:
        direct = [(i, rgb.copy()) for i, rgb in reader.iter_rgb(1, 5)]
    with FramePrefetcher(vid, 1, 5, depth=2) as pre:
        fetched = list(pre)
    assert [i for i, _ in fetched] == [i for i, _ in direct]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(direct, fetched, strict=True))

    broken = tmp_path / "cortado.mp4"
    with pytest.raises(RuntimeError), FfmpegVideoWriter(broken, 64, 48, 24.0) as writer:
        writer.write_rgb(np.zeros((48, 64, 3), dtype=np.uint8))
        raise RuntimeError("cancelado")
    assert not broken.exists()


def test_cache_signatures_tracks_shots_and_empty_clean_bg(tmp_path: Path) -> None:
    job = VideoJob(tmp_path / "job")
    job.ensure_dirs()
    shot = Shot(0, 0, 20)
    tgt = TargetSpec(0, 0, tmp_path / "a.glb", prompts=(PointPrompt(0.5, 0.5, True),), init_frame=3)
    psig = prompts_signature(tgt, shot)

    save_mask_npz(
        job.mask_path(0, 0),
        PackedMaskSequence(20, 8, 8),
        prompts_sig=np.array(psig),
        stride=np.int32(6),
        mask_sig=np.array(mask_signature(psig, 6)),
    )
    assert job.mask_matches(0, 0, psig)  # Paso automático: vale el que haya
    assert job.mask_matches(0, 0, psig, stride=6)
    assert not job.mask_matches(0, 0, psig, stride=1)  # Paso pedido distinto: recalcular
    assert job.mask_sig(0, 0) == mask_signature(psig, 6)

    # La pose depende del plano, de la máscara y de si lleva la boca leída del video.
    from curituber.video.contracts import CharacterTrack

    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=20,
        pose_2d=np.zeros((20, 33, 3), np.float32),
        boxes=np.zeros((20, 4), np.float32),
        mouth_open=np.zeros((20,), np.float32),
        valid=np.zeros((20,), bool),
    )
    sig_no_mouth = job.track_sig_for(tgt, shot, mouth_motion=False)
    job.save_track(track, sig_no_mouth)
    assert job.track_matches(0, 0, sig_no_mouth)
    assert not job.track_matches(0, 0, job.track_sig_for(tgt, shot, mouth_motion=True))
    assert not job.track_matches(0, 0, job.track_sig_for(tgt, Shot(0, 0, 15), mouth_motion=False))
    assert sig_no_mouth != track_signature(tgt, shot, mask_sig=None, mouth_motion=False)
    # Activar la boca no repite la pose: la guardada sin boca se reutiliza (y al revés).
    assert job.track_pose_reusable(tgt, shot, mouth_motion=True)
    assert not job.track_pose_reusable(tgt, shot, mouth_motion=False)
    assert not job.track_pose_reusable(tgt, Shot(0, 0, 15), mouth_motion=True)

    # Planos: los parámetros de detección se guardan aparte.
    job.save_shots([shot], {"detect_scenes": True, "scene_threshold": 0.42, "limit": 20})
    assert job.load_shots() == [shot]
    assert job.load_shots_params() == {"detect_scenes": True, "scene_threshold": 0.42, "limit": 20}

    # Un plano sin nada que borrar se recuerda y no se reintenta.
    assert not job.clean_bg_matches(0, "sig")
    job.save_clean_bg_sig(0, "sig", empty=True)
    assert job.clean_bg_matches(0, "sig") and not job.clean_bg_path(0).exists()
    assert not job.clean_bg_matches(0, "otra")

    prev = job.preview_job(120)
    assert prev.root.parent == job.root and prev.root != job.root
    assert clip_shots([Shot(0, 0, 50), Shot(1, 50, 200), Shot(2, 200, 300)], 120) == [
        Shot(0, 0, 50),
        Shot(1, 50, 120),
    ]


def test_analyze_shots_cache_respects_detection_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from curituber.video import pipeline

    vid = tmp_path / "clip.mp4"
    with FfmpegVideoWriter(vid, 64, 48, 24.0) as writer:
        for i in range(30):
            writer.write_rgb(np.full((48, 64, 3), (i * 8) % 255, dtype=np.uint8))
    calls: list[float] = []

    def fake_detect(path: Path, *, threshold: float, max_frames: int) -> list[Shot]:
        calls.append(threshold)
        return [Shot(0, 0, 10), Shot(1, 10, 30)]

    monkeypatch.setattr(pipeline, "detect_shots", fake_detect)
    cache = tmp_path / "cache"
    _, shots, _ = pipeline.analyze_video_shots(vid, cache_dir=cache, scene_threshold=0.42)
    assert len(shots) == 2 and calls == [0.42]
    pipeline.analyze_video_shots(vid, cache_dir=cache, scene_threshold=0.42)
    assert calls == [0.42]  # Mismo ajuste: caché
    pipeline.analyze_video_shots(vid, cache_dir=cache, scene_threshold=0.30)
    assert calls == [0.42, 0.30]  # Otro umbral: se vuelve a detectar
    _, single, _ = pipeline.analyze_video_shots(vid, cache_dir=cache, detect_scenes=False)
    assert single == [Shot(0, 0, 30)]


def test_worker_progress_is_streamed_and_cancel_kills_process() -> None:
    from curituber.video.pipeline import VideoWorkerError, _run_worker

    script = (
        "import sys, time\n"
        "print('cargando modelo...', flush=True)\n"
        "for i in range(1, 4):\n"
        "    print(f'@@progress {i} 3', flush=True)\n"
        "    time.sleep(0.05)\n"
    )
    seen: list[tuple[int, int]] = []
    _run_worker([sys.executable, "-c", script], on_progress=lambda d, t: seen.append((d, t)))
    assert seen == [(1, 3), (2, 3), (3, 3)]

    with pytest.raises(VideoWorkerError) as info:
        _run_worker([sys.executable, "-c", "print('detalle'); raise SystemExit('fallo claro')"])
    assert "fallo claro" in str(info.value) and "detalle" in info.value.details

    cancel = threading.Event()
    slow = "import time\nfor i in range(200):\n    print(f'@@progress {i} 200', flush=True)\n    time.sleep(0.05)\n"

    def _on_progress(done: int, _total: int) -> None:
        if done >= 2:
            cancel.set()

    with pytest.raises(VideoCancelled):
        _run_worker([sys.executable, "-c", slow], on_progress=_on_progress, cancel_event=cancel)


def test_progress_printer_and_durations() -> None:
    lines: list[str] = []
    printer = StageProgressPrinter(lines.append, inline=False)
    for done in (0, 10, 30, 60, 100):
        printer(ProgressEvent(1, 2, "segment", "Máscaras", done, 100))
    printer(ProgressEvent(2, 2, "render", "Render", 5, 10))
    printer.close()
    assert lines[0] == "  [1/2] Máscaras: 0 %"
    assert any("Máscaras: 50 %" in ln or "Máscaras: 60 %" in ln for ln in lines)
    assert any(ln.startswith("  ✓ [1/2] Máscaras") for ln in lines)
    assert lines[-1].startswith("  ✓ [2/2] Render")
    assert format_duration(42) == "42 s"
    assert format_duration(190) == "3 min 10 s"
    assert format_duration(3 * 3600 + 300) == "3 h 05 min"


def test_picker_undo_restores_cleared_shot_and_removed_target(tmp_path: Path) -> None:
    model = VideoPickerModel([Shot(0, 0, 30)], [AvatarOption("a", tmp_path / "a.glb")])
    model.seek_frame(4)
    model.add_point(0.2, 0.3)
    model.add_target()
    model.add_point(0.7, 0.3)
    assert model.summary_counts() == (2, 1)
    model.clear_shot()
    assert model.summary_counts() == (0, 0)
    assert model.undo() == "vaciar plano"
    assert model.summary_counts() == (2, 1)
    model.remove_active_target()
    assert model.summary_counts() == (1, 1)
    assert model.undo() == "quitar personaje"
    assert model.summary_counts() == (2, 1)

    # Marcar en otro frame avisa de que los clics anteriores se mueven.
    model.seek_frame(10)
    model.add_point(0.5, 0.5)
    assert "frame 5" in model.last_notice
    assert model.undo() == "clic"
    assert model.active_target is not None and model.active_target.init_frame == 4


def test_gpu_status_detects_cpu_package_conflict() -> None:
    base = dict(
        gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
        vram_mb=4096,
        ort_version="1.32.0",
        system_cuda_libs=True,
    )
    conflict = GpuStatus(
        available_providers=("AzureExecutionProvider", "CPUExecutionProvider"),
        selected_providers=("CPUExecutionProvider",),
        ort_cpu_installed=True,
        ort_gpu_installed=True,
        **base,  # type: ignore[arg-type]
    )
    assert conflict.has_conflict and not conflict.using_gpu
    assert conflict.can_enable == (sys.platform in ("linux", "win32"))
    assert conflict.recommended_extra == "gpu"
    assert "tapa" in conflict.summary()

    working = GpuStatus(
        available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        selected_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        ort_cpu_installed=False,
        ort_gpu_installed=True,
        **base,  # type: ignore[arg-type]
    )
    assert working.using_gpu and not working.has_conflict and not working.can_enable
    assert "RTX 3050" in working.summary()


@pytest.mark.skipif(not sam21_models_present(), reason="Modelos SAM 2.1 Tiny ONNX no descargados")
def test_sam21_chunked_tracking_gives_identical_masks(tmp_path: Path) -> None:
    """El modo por bloques (poca RAM) debe dar exactamente las mismas máscaras que el normal."""
    from curituber.video.segmentation import Sam21VideoSegmenter

    vid = tmp_path / "objs.mp4"
    w, h, n = 192, 144, 9
    with FfmpegVideoWriter(vid, w, h, 24.0) as writer:
        for i in range(n):
            frame = np.full((h, w, 3), (30, 34, 40), dtype=np.uint8)
            cv2.rectangle(frame, (20 + i * 4, 30 + i * 2), (70 + i * 4, 110 + i * 2), (220, 50, 50), -1)
            cv2.rectangle(frame, (140 - i * 3, 40), (180 - i * 3, 120), (40, 120, 230), -1)
            writer.write_rgb(frame)
    shot = Shot(0, 0, n)
    targets = [
        TargetSpec(0, 0, tmp_path / "a.glb", prompts=(PointPrompt(45 / w, 70 / h, True),), init_frame=2),
        TargetSpec(1, 0, tmp_path / "b.glb", prompts=(PointPrompt(150 / w, 80 / h, True),), init_frame=6),
    ]
    with Sam21VideoSegmenter(prefer_gpu=False) as seg:
        full = seg.track_shot(vid, shot, targets, tmp_path / "full", stride=2)
        chunked = seg.track_shot(vid, shot, targets, tmp_path / "chunk", stride=2, max_keyframes_in_ram=2)
    for tid in (0, 1):
        a, b = load_mask_sequence(full[tid]), load_mask_sequence(chunked[tid])
        assert a is not None and b is not None
        assert a.any() and np.array_equal(a.to_array(), b.to_array())
        with np.load(full[tid]) as da, np.load(chunked[tid]) as db:
            assert np.array_equal(da["scores"], db["scores"])
