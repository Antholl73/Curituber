"""Oclusiones de primer plano y profundidad por personaje usando Depth Anything V2 Small."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from curituber.core.topology import LEFT_ANKLE, RIGHT_ANKLE
from curituber.video.contracts import CharacterTrack, Shot, TargetSpec
from curituber.video.depth import DepthV2Session
from curituber.video.io import VideoFrameReader
from curituber.video.masks import load_mask_sequence

_MAX_OCC_DIM = 480
_ANKLE_CONF_MIN = 0.35


def normalize_depth_map(d_raw: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Normaliza un mapa de profundidad relativa `(mayor = más cerca)` a `[0..1+]` en `(out_h, out_w)`."""
    d = (
        cv2.resize(d_raw.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        if d_raw.shape[:2] != (out_h, out_w)
        else d_raw.astype(np.float32, copy=False)
    )
    d_lo, d_hi = np.percentile(d, [5.0, 98.0])
    span = max(1e-3, float(d_hi - d_lo))
    return np.clip((d - float(d_lo)) / span, -0.25, 1.35).astype(np.float32)


def compute_frame_occlusion(
    d_norm: np.ndarray,
    target_mask: np.ndarray,
    excluded_union_mask: np.ndarray,
    *,
    has_visible_feet: bool = False,
    margin_lo: float = 0.065,
    margin_hi: float = 0.135,
) -> tuple[np.ndarray, float]:
    """Calcula `(fg_mask_u8, target_depth)` para un personaje en un frame.

    - `fg_mask_u8`: `[0..255]` donde `255` indica objetos/personas claramente más cerca de cámara
      que el personaje (fuera de `excluded_union_mask`), que deben dibujarse por delante del avatar.
    - `target_depth`: profundidad normalizada representativa del personaje (para ordenar múltiples
      avatares de atrás hacia delante).
    """
    dh, dw = d_norm.shape[:2]
    empty = np.zeros((dh, dw), dtype=np.uint8)
    t_bool = target_mask.astype(np.bool_, copy=False)
    if not np.any(t_bool):
        return empty, 0.0

    excl = excluded_union_mask.astype(np.bool_, copy=False) | t_bool

    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_er = cv2.erode(t_bool.astype(np.uint8), k_er) > 0
    if not np.any(m_er):
        m_er = t_bool

    t_vals = d_norm[m_er]
    target_depth = float(np.percentile(t_vals, 65.0))
    target_front = float(np.percentile(t_vals, 72.0))

    ramp_w = max(1e-3, float(margin_hi - margin_lo))
    raw = np.clip((d_norm - (target_front + margin_lo)) / ramp_w, 0.0, 1.0).astype(np.float32)
    raw[excl] = 0.0
    if float(raw.max()) < 0.25:
        return empty, target_depth

    fg_bin = (raw >= 0.25).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, k_open)

    ys = np.where(t_bool)[0]
    y0, y1 = int(ys.min()), int(ys.max())
    th = max(1, y1 - y0)
    floor_cut_y = y1 - max(4, int(round(0.03 * th)))
    apply_floor_guard = bool(has_visible_feet) and (y1 < int(round(0.97 * dh)))
    min_area = max(24, int(round(0.0012 * dh * dw)))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin)
    keep = np.zeros((dh, dw), dtype=np.uint8)
    kept_any = False
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp_top = int(stats[lbl, cv2.CC_STAT_TOP])
        # Si el personaje está de pie con los tobillos visibles dentro del encuadre, el suelo plano
        # estrictamente por debajo de sus pies nunca es un oclusor real del avatar.
        if apply_floor_guard and comp_top >= floor_cut_y:
            continue
        keep[labels == lbl] = 255
        kept_any = True

    if not kept_any:
        return empty, target_depth

    # Conservar la rampa suave en el perímetro de las regiones válidas y suavizar bordes.
    keep_zone = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    soft = np.where(keep_zone, np.maximum(raw, keep.astype(np.float32) / 255.0), 0.0)
    soft = cv2.GaussianBlur(soft.astype(np.float32), (7, 7), 1.6)
    soft[excl] = 0.0
    fg_u8 = np.clip(soft * 255.0, 0.0, 255.0).astype(np.uint8)
    return fg_u8, target_depth


def _smooth_scalar_series(values: np.ndarray, valid: np.ndarray, radius: int = 3) -> np.ndarray:
    n = int(values.shape[0])
    if n < 3 or radius <= 0:
        return values.astype(np.float32, copy=True)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(1.0, radius * 0.72)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)
    out = values.astype(np.float32, copy=True)
    for i in range(n):
        if not valid[i]:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        sub_w = weights[(lo - (i - radius)) : (hi - (i - radius))] * valid[lo:hi].astype(np.float32)
        w_sum = float(sub_w.sum())
        if w_sum > 1e-6:
            out[i] = float(np.dot(values[lo:hi], sub_w) / w_sum)
    return out


def _feet_visible_flags(track: CharacterTrack | None, n: int) -> np.ndarray:
    flags = np.zeros((n,), dtype=np.bool_)
    if track is None:
        return flags
    limit = min(n, track.frame_count)
    for i in range(limit):
        if not track.valid[i]:
            continue
        la = track.pose_2d[i, LEFT_ANKLE]
        ra = track.pose_2d[i, RIGHT_ANKLE]
        la_ok = float(la[2]) >= _ANKLE_CONF_MIN and 0.02 <= float(la[1]) <= 0.96
        ra_ok = float(ra[2]) >= _ANKLE_CONF_MIN and 0.02 <= float(ra[1]) <= 0.96
        flags[i] = la_ok or ra_ok
    # Dilatar ±8 frames para que un frame borroso al saltar no apague la guardia del suelo.
    if np.any(flags) and n > 1:
        dilated = flags.copy()
        for i in range(n):
            lo = max(0, i - 8)
            hi = min(n, i + 9)
            if np.any(flags[lo:hi]):
                dilated[i] = True
        return dilated
    return flags


def compute_shot_occlusions(
    video_path: Path,
    shot: Shot,
    targets: list[TargetSpec],
    mask_paths_by_id: dict[int, Path],
    tracks_by_id: dict[int, CharacterTrack],
    depth_model_path: Path,
    out_dir: Path,
    *,
    shot_sig: str = "",
    stride: int = 0,
    input_size: int = 308,
    prefer_gpu: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
    session: DepthV2Session | None = None,
) -> dict[int, Path]:
    """Genera y guarda máscaras suaves de oclusión de primer plano para los objetivos del plano.

    `session` reutiliza una `DepthV2Session` abierta entre planos (no se cierra al terminar).
    """
    n = shot.frame_count
    active = [t for t in targets if t.target_id in mask_paths_by_id and mask_paths_by_id[t.target_id].is_file()]
    if n <= 0 or not active or not depth_model_path.is_file():
        return {}

    # Determinar resolución compacta de trabajo desde la primera máscara SAM 2.1 y escalar cada
    # personaje a `(n, dh, dw)` booleano. Las máscaras completas se leen empaquetadas a 1 bit y
    # se desempaquetan frame a frame (un personaje cada vez), sin cargar varios GB de golpe.
    small_masks: dict[int, np.ndarray] = {}
    src_h = src_w = 0
    dh = dw = 0
    for tgt in active:
        m = load_mask_sequence(mask_paths_by_id[tgt.target_id])
        if m is None:
            continue
        if src_h == 0:
            src_h, src_w = m.height, m.width
            if src_h <= 0 or src_w <= 0:
                return {}
            scale = min(1.0, float(_MAX_OCC_DIM) / float(max(src_h, src_w)))
            dw = max(32, int(round(src_w * scale)))
            dh = max(32, int(round(src_h * scale)))
        arr = np.zeros((n, dh, dw), dtype=np.bool_)
        lim = min(n, len(m))
        for i in range(lim):
            mi = m[i]
            if mi.shape != (dh, dw):
                arr[i] = cv2.resize(mi, (dw, dh), interpolation=cv2.INTER_NEAREST) > 127
            else:
                arr[i] = mi > 127
        small_masks[tgt.target_id] = arr
        del m

    if src_h <= 0 or src_w <= 0:
        return {}
    active = [t for t in active if t.target_id in small_masks]

    body_ids = [t.target_id for t in active if t.mode == "body"]
    feet_flags = {t.target_id: _feet_visible_flags(tracks_by_id.get(t.target_id), n) for t in active}

    fg_out = {t.target_id: np.zeros((n, dh, dw), dtype=np.uint8) for t in active}
    depth_out = {t.target_id: np.zeros((n,), dtype=np.float32) for t in active}
    depth_valid = {t.target_id: np.zeros((n,), dtype=np.bool_) for t in active}

    k_other = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _process_frame(loc: int, d_norm: np.ndarray) -> None:
        # Unión de otros personajes `body` dilatada 2 px para no repintar su halo original.
        for tgt in active:
            tid = tgt.target_id
            m_t = small_masks[tid][loc]
            if not np.any(m_t):
                continue
            other_union = np.zeros((dh, dw), dtype=np.bool_)
            for oid in body_ids:
                if oid != tid:
                    other_union |= small_masks[oid][loc]
            if np.any(other_union):
                other_union = cv2.dilate(other_union.astype(np.uint8), k_other) > 0
            excl = m_t | other_union
            fg_u8, t_depth = compute_frame_occlusion(
                d_norm,
                m_t,
                excl,
                has_visible_feet=bool(feet_flags[tid][loc]),
            )
            fg_out[tid][loc] = fg_u8
            depth_out[tid][loc] = t_depth
            depth_valid[tid][loc] = True

    own_session = session is None
    if session is None:
        session = DepthV2Session(depth_model_path, prefer_gpu=prefer_gpu)
    try:
        eff_stride = int(stride) if int(stride) > 0 else (2 if session.is_using_gpu else 4)
        kf_set = set(range(0, n, eff_stride)) | {n - 1}
        prev_kf = -1
        prev_d: np.ndarray | None = None

        with VideoFrameReader(video_path) as reader:
            for frame_idx, rgb in reader.iter_rgb(shot.start_frame, shot.end_frame):
                loc = frame_idx - shot.start_frame
                if loc < 0 or loc >= n or loc not in kf_set:
                    continue
                d_raw = session.infer_raw(rgb, input_size=input_size)
                curr_d = normalize_depth_map(d_raw, dw, dh)
                if prev_d is None:
                    for j in range(0, loc + 1):
                        _process_frame(j, curr_d)
                else:
                    gap = max(1, loc - prev_kf)
                    for j in range(prev_kf + 1, loc):
                        t = float(j - prev_kf) / float(gap)
                        d_interp = (1.0 - t) * prev_d + t * curr_d
                        _process_frame(j, d_interp)
                    _process_frame(loc, curr_d)
                prev_kf = loc
                prev_d = curr_d
                if on_progress is not None:
                    on_progress(loc + 1, n)
    finally:
        if own_session:
            session.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[int, Path] = {}
    for tgt in active:
        tid = tgt.target_id
        sm_depth = _smooth_scalar_series(depth_out[tid], depth_valid[tid], radius=3)
        dst = out_dir / f"shot_{shot.index:03d}_target_{tid:02d}.npz"
        np.savez_compressed(
            dst,
            fg_masks=fg_out[tid],
            target_depth=sm_depth,
            occlusion_sig=np.array(shot_sig),
        )
        saved[tid] = dst
    return saved
