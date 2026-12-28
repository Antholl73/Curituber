"""Detección ligera de cortes de plano (shots) en CPU por cuadrícula espacial HSV."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from curituber.video.contracts import Shot
from curituber.video.io import VideoFrameReader

_THUMB_W = 160
_THUMB_H = 90
_GRID_ROWS = 3
_GRID_COLS = 4
_GRID_CELLS = _GRID_ROWS * _GRID_COLS
_H_BINS = 12
_S_BINS = 8


def _frame_signature(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Histograma HS en cuadrícula 4×3 + miniatura de luminancia.

    Dividir el frame en 12 celdas detecta contraplanos dentro de la misma habitación (misma
    paleta global de color pero distribución espacial distinta) sin falsos cortes en paneos.
    """
    small = cv2.resize(rgb, (_THUMB_W, _THUMB_H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    cell_h = _THUMB_H // _GRID_ROWS
    cell_w = _THUMB_W // _GRID_COLS
    hists: list[np.ndarray] = []
    for r in range(_GRID_ROWS):
        for c in range(_GRID_COLS):
            patch = hsv[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            h = cv2.calcHist([patch], [0, 1], None, [_H_BINS, _S_BINS], [0, 180, 0, 256])
            cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1)
            hists.append(h.reshape(-1))
    luma = hsv[:, :, 2].astype(np.float32) * (1.0 / 255.0)
    return np.concatenate(hists), luma


def frame_cut_score(
    prev_sig: tuple[np.ndarray, np.ndarray],
    curr_sig: tuple[np.ndarray, np.ndarray],
) -> float:
    """Distancia combinada `[0..1]` entre frames consecutivos (cuadrícula HS + luminancia)."""
    prev_hist, prev_luma = prev_sig
    curr_hist, curr_luma = curr_sig
    hist_diff = 0.5 * float(np.abs(prev_hist - curr_hist).sum()) / _GRID_CELLS
    luma_diff = float(np.abs(prev_luma - curr_luma).mean())
    return 0.65 * hist_diff + 0.35 * luma_diff


def detect_shots_from_scores(
    scores: np.ndarray,
    total_frames: int,
    *,
    threshold: float = 0.42,
    min_shot_frames: int = 10,
) -> list[Shot]:
    """Convierte distancias entre frames consecutivos en una lista de `Shot`s contiguos."""
    if total_frames <= 0:
        return []
    cuts = [0]
    min_gap = max(1, int(min_shot_frames))
    for i, score in enumerate(scores):
        cut_frame = i + 1
        if cut_frame >= total_frames:
            break
        if float(score) >= threshold and (cut_frame - cuts[-1]) >= min_gap:
            if (total_frames - cut_frame) >= max(3, min_gap // 2):
                cuts.append(cut_frame)
    cuts.append(total_frames)
    return [
        Shot(index=idx, start_frame=cuts[idx], end_frame=cuts[idx + 1])
        for idx in range(len(cuts) - 1)
    ]


def detect_shots(
    video_path: Path,
    *,
    threshold: float = 0.42,
    min_shot_s: float = 0.40,
    max_frames: int = 0,
) -> list[Shot]:
    """Recorre el video en CPU y devuelve los planos continuos detectados."""
    scores: list[float] = []
    prev_sig: tuple[np.ndarray, np.ndarray] | None = None
    total = 0
    fps = 30.0

    with VideoFrameReader(video_path) as reader:
        fps = reader.fps
        limit = max_frames if max_frames > 0 else None
        for _, rgb in reader.iter_rgb(0, limit):
            sig = _frame_signature(rgb)
            if prev_sig is not None:
                scores.append(frame_cut_score(prev_sig, sig))
            prev_sig = sig
            total += 1

    if total <= 0:
        return []
    min_frames = max(6, int(round(fps * min_shot_s)))
    return detect_shots_from_scores(
        np.asarray(scores, dtype=np.float32),
        total,
        threshold=threshold,
        min_shot_frames=min_frames,
    )
