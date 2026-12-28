"""Pruebas unitarias del borrado de fondo híbrido (Hito 6.3: mediana temporal + LaMa ONNX)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from curituber.assets.models import MODEL_SPECS, get_models_dir
from curituber.video.contracts import Shot
from curituber.video.inpaint import (
    HybridVideoInpainter,
    LamaInpainterSession,
    build_temporal_median_plate,
    detect_static_camera,
    dilate_inpaint_masks,
    merge_union_masks,
)
from curituber.video.io import FfmpegVideoWriter, VideoFrameReader
from curituber.video.job import VideoJob

_LAMA_PATH = get_models_dir() / MODEL_SPECS["lama"].filename


def _textured_room(h: int, w: int) -> np.ndarray:
    """Fondo sintético con textura nítida (patrón de ladrillos/cuadrícula) para probar homografía."""
    rng = np.random.default_rng(42)
    base = np.full((h, w, 3), (70, 130, 175), dtype=np.uint8)
    for y in range(0, h, 24):
        cv2.line(base, (0, y), (w, y), (45, 95, 135), 2)
    for x in range(0, w, 32):
        cv2.line(base, (x, 0), (x, h), (55, 110, 150), 2)
    # Puntos y bloques de alto contraste en esquinas/bordes para seguimiento LK fiable.
    for _ in range(45):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        col = tuple(int(c) for c in rng.integers(30, 230, size=3))
        cv2.rectangle(base, (cx - 5, cy - 5), (cx + 5, cy + 5), col, -1)
    return base


def test_detect_static_vs_moving_camera_ignores_moving_character() -> None:
    h, w = 160, 240
    bg = _textured_room(h, w)
    static_frames: list[np.ndarray] = []
    static_masks: list[np.ndarray] = []
    for i in range(6):
        fr = bg.copy()
        m = np.zeros((h, w), dtype=np.uint8)
        x0 = 40 + i * 24
        cv2.rectangle(fr, (x0, 40), (x0 + 36, 130), (230, 40, 40), -1)
        cv2.rectangle(m, (x0 - 4, 36), (x0 + 40, 134), 255, -1)
        static_frames.append(fr)
        static_masks.append(m)
    assert detect_static_camera(static_frames, static_masks) is True

    # Ahora desplazar la cámara horizontalmente 8 px por frame -> cámara en movimiento.
    big_bg = _textured_room(h, w + 80)
    moving_frames = [big_bg[:, i * 10 : i * 10 + w].copy() for i in range(6)]
    empty_masks = [np.zeros((h, w), dtype=np.uint8) for _ in range(6)]
    assert detect_static_camera(moving_frames, empty_masks) is False


def test_temporal_median_plate_recovers_exact_background_and_flags_persistent_holes() -> None:
    h, w = 100, 140
    bg = np.full((h, w, 3), (40, 170, 90), dtype=np.uint8)
    bg[:, :70] = (50, 90, 200)

    # Caso 1: el objeto se mueve de izquierda a derecha -> 100 % del fondo se recupera sin huecos.
    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for i in range(6):
        fr = bg.copy()
        m = np.zeros((h, w), dtype=np.uint8)
        x0 = 10 + i * 20
        fr[20:80, x0 : x0 + 20] = (240, 30, 30)
        m[20:80, x0 : x0 + 20] = 255
        frames.append(fr)
        masks.append(m)
    plate, hole = build_temporal_median_plate(frames, masks)
    assert not np.any(hole)
    assert np.allclose(plate, bg, atol=1)

    # Caso 2: un bloque nunca se mueve -> `hole` marca exactamente esa zona persistente.
    stuck_masks = [np.zeros((h, w), dtype=np.uint8) for _ in range(6)]
    for m in stuck_masks:
        m[30:60, 50:80] = 255
    _, hole2 = build_temporal_median_plate(frames, stuck_masks)
    assert int((hole2[30:60, 50:80] > 0).sum()) == 30 * 30
    assert int((hole2[:20, :20] > 0).sum()) == 0


def test_clean_bg_cache_signature_and_union_dilation(tmp_path: Path) -> None:
    job = VideoJob(tmp_path / "job")
    job.ensure_dirs()
    assert job.clean_bg_matches(0, "abc") is False
    job.clean_bg_path(0).write_bytes(b"mp4")
    job.save_clean_bg_sig(0, "abc")
    assert job.clean_bg_matches(0, "abc") is True
    assert job.clean_bg_matches(0, "xyz") is False

    m0 = np.zeros((4, 80, 100), dtype=np.uint8)
    m1 = np.zeros((4, 80, 100), dtype=np.uint8)
    m0[:, 20:40, 20:35] = 255
    m1[:, 20:40, 60:75] = 255
    p0, p1 = tmp_path / "m0.npz", tmp_path / "m1.npz"
    np.savez_compressed(p0, masks=m0)
    np.savez_compressed(p1, masks=m1)
    union = merge_union_masks([p0, p1], 4)
    assert union is not None
    assert int((union[0] > 0).sum()) == 2 * (20 * 15)
    dil = dilate_inpaint_masks(union, height=80)
    assert int((dil[0] > 0).sum()) > int((union[0] > 0).sum())


@pytest.mark.skipif(not _LAMA_PATH.is_file(), reason="Modelo lama_fp32.onnx no descargado")
def test_lama_onnx_inpaints_crop_and_hybrid_inpaint_handles_static_and_moving(tmp_path: Path) -> None:
    h, w = 240, 320
    # 1. Prueba directa de `LamaInpainterSession.inpaint_crop`: borrar cuadro magenta sobre azul.
    room = np.full((h, w, 3), (60, 140, 210), dtype=np.uint8)
    dirty = room.copy()
    dirty[80:160, 120:200] = (230, 20, 220)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[76:164, 116:204] = 255

    with LamaInpainterSession(_LAMA_PATH, prefer_gpu=False) as lama:
        cleaned = lama.inpaint_crop(dirty, mask)

    # El centro borrado debe volver al tono azul (error medio bajo) y fuera queda idéntico.
    center_err = float(np.abs(cleaned[90:150, 130:190].astype(np.float32) - room[90:150, 130:190]).mean())
    assert center_err < 18.0
    assert np.array_equal(cleaned[:40, :40], room[:40, :40])

    # 2. Prueba end-to-end en video con cámara en movimiento (paneo horizontal) + personaje rojo.
    big_bg = _textured_room(h, w + 64)
    vid = tmp_path / "pan.mp4"
    n = 6
    masks = np.zeros((n, h, w), dtype=np.uint8)
    with FfmpegVideoWriter(vid, w, h, 24.0) as writer:
        for i in range(n):
            fr = big_bg[:, i * 10 : i * 10 + w].copy()
            # Personaje rojo brillante moviéndose en el centro.
            x0 = 130 + i * 4
            cv2.rectangle(fr, (x0, 70), (x0 + 44, 180), (245, 25, 25), -1)
            cv2.rectangle(masks[i], (x0, 70), (x0 + 44, 180), 255, -1)
            writer.write_rgb(fr)

    mask_npz = tmp_path / "m.npz"
    np.savez_compressed(mask_npz, masks=masks)
    out_mp4 = tmp_path / "clean_bg.mp4"

    with HybridVideoInpainter(_LAMA_PATH, prefer_gpu=False) as inp:
        inp.inpaint_shot(vid, Shot(0, 0, n), [mask_npz], out_mp4, fps=24.0, stride=3)

    assert out_mp4.is_file()
    with VideoFrameReader(out_mp4) as reader:
        out_frames = [rgb.copy() for _, rgb in reader.iter_rgb(0, n)]
    assert len(out_frames) == n
    # En el frame medio (f=3), el bloque rojo brillante (R>200, G<60) debe haber desaparecido.
    patch = out_frames[3][85:165, 148:178]
    red_dominance = float(patch[:, :, 0].mean() - patch[:, :, 1].mean())
    assert red_dominance < 35.0
