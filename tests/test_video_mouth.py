"""Movimiento de boca en video: apertura por cara, suavizado, caché y reutilización de la pose."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from curituber.core.topology import LEFT_EYE, NOSE, RIGHT_EYE
from curituber.tracking.mouth import mouth_openness
from curituber.video import _worker
from curituber.video.contracts import (
    TRACK_SIG_VERSION,
    CharacterTrack,
    PointPrompt,
    Shot,
    TargetSpec,
    VideoMeta,
    track_signature,
)
from curituber.video.job import VideoJob
from curituber.video.mouth_track import _head_square, _pick_face, smooth_mouth_series


def _face(gap: float, width: float = 0.2) -> np.ndarray:
    """478 puntos con los labios por dentro separados `gap` y la boca de ancho `width`."""
    pts = np.zeros((478, 3), dtype=np.float32)
    pts[13] = (0.5, 0.6, 0.0)
    pts[14] = (0.5, 0.6 + gap, 0.0)
    pts[78] = (0.5 - width / 2, 0.6, 0.0)
    pts[308] = (0.5 + width / 2, 0.6, 0.0)
    return pts


def test_closed_mouth_is_zero_and_open_mouth_is_high() -> None:
    assert mouth_openness(_face(0.004), {}) == 0.0
    assert mouth_openness(_face(0.1), {}) > 0.8  # Separación de media boca: muy abierta
    assert 0.1 < mouth_openness(_face(0.03), {}) < 0.4  # Hablando bajito


def test_a_smile_showing_teeth_does_not_open_the_mouth() -> None:
    # Al sonreír los labios se separan (dientes) sin bajar la mandíbula.
    smile = {"mouthSmileLeft": 0.7, "mouthSmileRight": 0.7, "jawOpen": 0.01}
    assert mouth_openness(_face(0.05), smile) < 0.1
    # Riendo con la boca abierta sí se abre, aunque sonría.
    assert mouth_openness(_face(0.11), smile) > 0.6


def test_jaw_open_counts_even_when_the_lips_look_closed() -> None:
    assert mouth_openness(_face(0.004), {"jawOpen": 0.5}) > 0.8


def test_smoothing_fills_short_gaps_and_closes_long_ones() -> None:
    raw = np.full((30,), 0.9, dtype=np.float32)
    seen = np.ones((30,), dtype=bool)
    seen[10:13] = False  # Hueco corto: se une con los vecinos
    seen[18:30] = False  # Sin cara el resto: boca cerrada
    raw[~seen] = 0.0
    out = smooth_mouth_series(raw, seen)
    assert np.all(out[9:14] > 0.8)
    assert np.all(out[20:] == 0.0)


def test_smoothing_drops_one_frame_spikes_and_keeps_real_speech() -> None:
    raw = np.zeros((40,), dtype=np.float32)
    raw[5] = 1.0  # Pico de un solo frame (error del detector)
    raw[20:26] = 0.9  # Sílaba de 6 frames
    out = smooth_mouth_series(raw, np.ones((40,), dtype=bool))
    assert out[5] < 0.05
    assert out[22] > 0.8


def test_resting_mouth_of_the_character_counts_as_closed() -> None:
    # Labios siempre un poco separados (0.2) que a ratos se abren del todo.
    raw = np.full((60,), 0.2, dtype=np.float32)
    raw[30:40] = 1.0
    out = smooth_mouth_series(raw, np.ones((60,), dtype=bool))
    assert out[10] == pytest.approx(0.0, abs=1e-6)
    assert out[35] == pytest.approx(1.0, abs=1e-6)


def test_no_face_seen_means_closed_mouth() -> None:
    out = smooth_mouth_series(np.zeros((12,), np.float32), np.zeros((12,), bool))
    assert out.shape == (12,) and not out.any()


def test_head_square_needs_the_nose() -> None:
    pose = np.zeros((33, 3), dtype=np.float32)
    assert _head_square(pose, 640, 480) is None
    pose[NOSE] = (0.5, 0.3, 0.9)
    pose[LEFT_EYE] = (0.52, 0.28, 0.9)
    pose[RIGHT_EYE] = (0.48, 0.28, 0.9)
    cx, cy, size = _head_square(pose, 640, 480) or (0.0, 0.0, 0.0)
    assert (cx, cy) == pytest.approx((320.0, 144.0))
    assert size == pytest.approx(2.4 * 0.04 * 640)


def test_picks_the_face_of_the_character_not_its_neighbour() -> None:
    def _lms(nose_x: float) -> list[SimpleNamespace]:
        pts = [SimpleNamespace(x=0.0, y=0.0) for _ in range(478)]
        pts[1] = SimpleNamespace(x=nose_x, y=0.5)
        return pts

    result = SimpleNamespace(face_landmarks=[_lms(0.9), _lms(0.52)])
    # Recorte de 200 px desde (100, 100): la nariz del personaje está en (200, 200).
    assert _pick_face(result, (100.0, 100.0), 200.0, (200.0, 200.0), 60.0) == 1  # type: ignore[arg-type]
    only_other = SimpleNamespace(face_landmarks=[_lms(0.9)])
    assert _pick_face(only_other, (100.0, 100.0), 200.0, (200.0, 200.0), 60.0) is None  # type: ignore[arg-type]


def test_poses_saved_before_without_mouth_stay_valid() -> None:
    # La firma sin boca es la misma que tenían las poses guardadas sin lip-sync.
    shot = Shot(2, 10, 40)
    tgt = TargetSpec(0, 2, Path("a.glb"))
    old = {"v": TRACK_SIG_VERSION, "shot": [2, 10, 40], "mask": "m1", "lipsync": False}
    old_sig = hashlib.sha1(json.dumps(old, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    assert track_signature(tgt, shot, mask_sig="m1", mouth_motion=False) == old_sig
    assert track_signature(tgt, shot, mask_sig="m1", mouth_motion=True) != old_sig


def _job_with_track(tmp_path: Path, *, mouth_motion: bool) -> tuple[VideoJob, TargetSpec, Shot]:
    job = VideoJob(tmp_path / "job")
    shot = Shot(0, 0, 8)
    tgt = TargetSpec(0, 0, tmp_path / "a.glb", prompts=(PointPrompt(0.5, 0.5, True),))
    job.save_meta(VideoMeta(tmp_path / "clip.mp4", 64, 48, 24.0, 8, 8 / 24.0))
    job.save_shots([shot])
    job.save_targets([tgt])
    track = CharacterTrack(
        target_id=0,
        shot_index=0,
        start_frame=0,
        end_frame=8,
        pose_2d=np.full((8, 33, 3), 0.5, np.float32),
        boxes=np.zeros((8, 4), np.float32),
        mouth_open=np.full((8,), 0.7 if mouth_motion else 0.0, np.float32),
        valid=np.ones((8,), bool),
    )
    job.save_track(track, job.track_sig_for(tgt, shot, mouth_motion=mouth_motion))
    return job, tgt, shot


def _pose_args(tmp_path: Path, job: VideoJob, *extra: str) -> list[str]:
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "face_landmarker.task").write_bytes(b"x")
    return ["pose", "--video", str(tmp_path / "clip.mp4"), "--job-dir", str(job.root),
            "--models-dir", str(models), "--no-download", *extra]  # fmt: skip


def test_turning_mouth_on_reuses_the_saved_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job, tgt, shot = _job_with_track(tmp_path, mouth_motion=False)

    def _no_pose(*_a: object, **_k: object) -> None:
        raise AssertionError("no debe repetir la pose")

    def _fake_mouth(_video: Path, _shot: Shot, track: CharacterTrack, *_a: object, **_k: object) -> CharacterTrack:
        return replace(track, mouth_open=np.full_like(track.mouth_open, 0.4))

    monkeypatch.setattr(_worker, "extract_shot_pose_track", _no_pose)
    monkeypatch.setattr(_worker, "enrich_track_with_mouth", _fake_mouth)
    assert _worker.main(_pose_args(tmp_path, job, "--mouth-motion")) == 0

    assert job.track_matches(0, 0, job.track_sig_for(tgt, shot, mouth_motion=True))
    loaded = job.load_track(0, 0)
    assert loaded is not None and np.allclose(loaded.mouth_open, 0.4)


def test_turning_mouth_off_clears_it_without_redoing_the_pose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, tgt, shot = _job_with_track(tmp_path, mouth_motion=True)

    def _no_pose(*_a: object, **_k: object) -> None:
        raise AssertionError("no debe repetir la pose")

    monkeypatch.setattr(_worker, "extract_shot_pose_track", _no_pose)
    assert _worker.main(_pose_args(tmp_path, job)) == 0

    assert job.track_matches(0, 0, job.track_sig_for(tgt, shot, mouth_motion=False))
    loaded = job.load_track(0, 0)
    assert loaded is not None and not loaded.mouth_open.any()
