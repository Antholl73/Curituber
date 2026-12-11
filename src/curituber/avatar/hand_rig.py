"""Detección de dedos en alta resolución y generación de dedos 3D volumétricos (cápsulas).

Sobre la rejilla del cuerpo (~7.6 mm/celda) los dedos miden solo 2 celdas y quedan planos.
Aquí se detectan sobre la silueta original (896 px) —o desde guías manuales base/medio/punta—,
se anclan las bases estrictamente dentro de la palma real, se recorta la palma limpiamente y
se generan 5 cápsulas 3D cerradas por ambos extremos con 2 falanges y textura palma/dorso.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.parts import L_ARM
from curituber.avatar.pose_points import HandFingerGuides
from curituber.avatar.rest_skeleton import Joint
from curituber.retarget.skeleton import CANONICAL_BONES

_JOINT_INDEX = {name: i for i, name in enumerate(CANONICAL_BONES)}
_FOUR_FINGERS = ("Pinky", "Ring", "Middle", "Index")
_ORDERED_FINGERS = (*_FOUR_FINGERS, "Thumb")
_MIN_TIP_DIST_M = 0.072
_MAX_HAND_REACH_M = 0.24
_MIN_PEAKS = 3
_RADIAL_SEGS = 12
_PALM_ANCHOR_M = 0.018  # Anclaje interno dirigido hacia el centro de la palma


@dataclass(frozen=True)
class FingerSpec:
    """Geometría 2D real (base -> articulación media -> punta) en espacio local de muñeca."""

    name: str  # "Thumb" | "Index" | "Middle" | "Ring" | "Pinky"
    base_local: tuple[float, float]  # (along, across) m del nudillo MCP (o CMC en pulgar)
    mid_local: tuple[float, float]  # (along, across) m de PIP (o MCP en pulgar)
    tip_local: tuple[float, float]  # (along, across) m de la punta
    radius_m: float
    base_uv: tuple[float, float]
    mid_uv: tuple[float, float]
    tip_uv: tuple[float, float]


@dataclass(frozen=True)
class HandFingerMesh:
    """Malla 3D volumétrica de los 5 dedos de una mano lista para sumar al avatar."""

    positions: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    front_uv: np.ndarray  # (V, 2) float32 en [0..1] de la imagen frontal
    dorsal: np.ndarray  # (V,) float32 [0=palma, 1=dorso]
    joints: np.ndarray  # (V, 4) uint16
    weights: np.ndarray  # (V, 4) float32
    indices: np.ndarray  # (I,) uint32
    knuckles: dict[str, Joint]  # Pivotes 3D MCP/CMC y PIP/MCP ya pronados
    ring_grid: tuple[int, int, int]  # (n_fingers, n_rings, n_cols) para empaquetado UV


def _smoothstep(x: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((x - low) / max(1e-6, high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hand_frame(layout: CharacterLayout, part: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve `(wrist_w, dir_src, up_src)` en metros 2D de la imagen frontal."""
    side = 1.0 if part == L_ARM else -1.0
    el_uv, wr_uv = (layout.el_l, layout.wr_l) if part == L_ARM else (layout.el_r, layout.wr_r)
    el_w = np.array(layout.to_world_xy(*el_uv), dtype=np.float64)
    wr_w = np.array(layout.to_world_xy(*wr_uv), dtype=np.float64)
    vec = wr_w - el_w
    length = max(1e-3, float(np.hypot(*vec)))
    dir_src = vec / length
    up_src = side * np.array([-dir_src[1], dir_src[0]], dtype=np.float64)
    return wr_w, dir_src, up_src


def _uv_to_local(
    layout: CharacterLayout,
    wr_w: np.ndarray,
    dir_src: np.ndarray,
    up_src: np.ndarray,
    uv: tuple[float, float],
) -> tuple[float, float]:
    wx, wy = layout.to_world_xy(uv[0], uv[1])
    rx, ry = wx - wr_w[0], wy - wr_w[1]
    return float(rx * dir_src[0] + ry * dir_src[1]), float(rx * up_src[0] + ry * up_src[1])


def _local_to_front_uv(
    layout: CharacterLayout,
    wr_w: np.ndarray,
    dir_src: np.ndarray,
    up_src: np.ndarray,
    along: np.ndarray,
    across: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    wx = wr_w[0] + along * dir_src[0] + across * up_src[0]
    wy = wr_w[1] + along * dir_src[1] + across * up_src[1]
    return layout.to_image_uv(wx, wy)


def _point_uv(
    layout: CharacterLayout,
    wr_w: np.ndarray,
    dir_src: np.ndarray,
    up_src: np.ndarray,
    local_pt: tuple[float, float],
) -> tuple[float, float]:
    u, v = _local_to_front_uv(
        layout, wr_w, dir_src, up_src, np.array([local_pt[0]]), np.array([local_pt[1]])
    )
    return float(np.clip(u[0], 0.0, 1.0)), float(np.clip(v[0], 0.0, 1.0))


def _sample_hand_pixels_hi_res(
    alpha: np.ndarray,
    layout: CharacterLayout,
    part: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrae los píxeles de la mano en la imagen de alta resolución en `(along, across)` metros."""
    h, w = alpha.shape
    wr_w, dir_src, up_src = _hand_frame(layout, part)
    wr_u, wr_v = layout.to_image_uv(np.array([wr_w[0]]), np.array([wr_w[1]]))
    cx, cy = int(round(float(wr_u[0]) * w)), int(round(float(wr_v[0]) * h))
    rad_px = max(24, int(round(_MAX_HAND_REACH_M / max(1e-4, layout.meter_per_norm_y) * h)))
    x0, x1 = max(0, cx - rad_px), min(w, cx + rad_px + 1)
    y0, y1 = max(0, cy - rad_px), min(h, cy + rad_px + 1)

    crop = (alpha[y0:y1, x0:x1] > 0.35).astype(np.uint8)
    if not crop.any():
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    n_lbl, labels = cv2.connectedComponents(crop, connectivity=8)
    if n_lbl > 2:
        lx = int(np.clip(cx - x0, 0, crop.shape[1] - 1))
        ly = int(np.clip(cy - y0, 0, crop.shape[0] - 1))
        target = int(labels[ly, lx])
        if target == 0:
            ys, xs = np.nonzero(crop)
            best = int(np.argmin((xs - lx) ** 2 + (ys - ly) ** 2))
            target = int(labels[ys[best], xs[best]])
        crop = (labels == target).astype(np.uint8)

    rows, cols = np.nonzero(crop)
    u = (cols + x0 + 0.5) / max(1, w)
    v = (rows + y0 + 0.5) / max(1, h)
    wx = (u - layout.center_x) * layout.aspect_w_over_h * layout.meter_per_norm_y
    wy = layout.world_offset_y + (layout.bottom_y - v) * layout.meter_per_norm_y
    rx, ry = wx - wr_w[0], wy - wr_w[1]
    along = rx * dir_src[0] + ry * dir_src[1]
    across = rx * up_src[0] + ry * up_src[1]
    keep = (along > -0.02) & (np.hypot(along, across) <= _MAX_HAND_REACH_M)
    return along[keep], across[keep]


def _detect_tips_hi_res(
    along: np.ndarray, across: np.ndarray
) -> dict[str, tuple[float, float]] | None:
    """Detecta las 5 puntas `(along, across)` m con resolución angular de 2° sobre la mano 896px."""
    if len(along) < 40:
        return None
    dists = np.hypot(along, across)
    angles = np.degrees(np.arctan2(across, np.maximum(1e-4, along)))
    bins = np.linspace(-80.0, 90.0, 86)  # 2° por bin
    max_d = np.zeros(len(bins) - 1, dtype=np.float32)
    for bi in range(len(bins) - 1):
        in_b = (angles >= bins[bi]) & (angles < bins[bi + 1]) & (along > 0.015)
        if np.any(in_b):
            max_d[bi] = float(dists[in_b].max())

    smooth = np.convolve(np.pad(max_d, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    peaks: list[tuple[int, float, float]] = []
    for bi in range(1, len(smooth) - 1):
        val = float(max_d[bi])
        if val >= _MIN_TIP_DIST_M and smooth[bi] >= smooth[bi - 1] and smooth[bi] >= smooth[bi + 1]:
            ang = 0.5 * (float(bins[bi]) + float(bins[bi + 1]))
            if peaks and (bi - peaks[-1][0]) < 4:  # Separación mínima de 8°
                if val > peaks[-1][2]:
                    peaks[-1] = (bi, ang, val)
            else:
                peaks.append((bi, ang, val))

    if len(peaks) < _MIN_PEAKS:
        return None
    if len(peaks) > 5:
        top5 = sorted(peaks, key=lambda p: p[2], reverse=True)[:5]
        peaks = sorted(top5, key=lambda p: p[1])

    rays = [(ang, dist) for _, ang, dist in peaks]
    thumb = rays[-1]
    four = list(rays[:-1])
    while len(four) < 4:
        gaps = [four[i + 1][0] - four[i][0] for i in range(len(four) - 1)]
        if not gaps:
            four.append((four[0][0] - 14.0, four[0][1] * 0.92))
            four.sort(key=lambda r: r[0])
            continue
        idx = int(np.argmax(gaps))
        mid = (0.5 * (four[idx][0] + four[idx + 1][0]), 0.5 * (four[idx][1] + four[idx + 1][1]))
        four.insert(idx + 1, mid)

    tips: dict[str, tuple[float, float]] = {}
    for fname, (ang, dist) in zip(_ORDERED_FINGERS, (*four[:4], thumb), strict=True):
        rad = math.radians(ang)
        tips[fname] = (math.cos(rad) * dist, math.sin(rad) * dist)
    return tips


def _palm_span_at(
    along: np.ndarray,
    across: np.ndarray,
    al_center: float,
    half_band: float = 0.012,
    *,
    ac_limit: float | None = None,
) -> tuple[float, float] | None:
    """Devuelve el tramo contiguo más ancho `[ac_min, ac_max]` de la palma en `al_center`."""
    in_band = np.abs(along - al_center) <= half_band
    if ac_limit is not None:
        in_band = in_band & (across <= ac_limit)
    if int(in_band.sum()) < 8:
        return None
    vals = np.sort(across[in_band])
    gaps = np.flatnonzero(np.diff(vals) > 0.008)
    starts = np.concatenate([[0], gaps + 1])
    ends = np.concatenate([gaps, [len(vals) - 1]])
    best = int(np.argmax(vals[ends] - vals[starts]))
    lo, hi = float(vals[starts[best]]), float(vals[ends[best]])
    return (lo, hi) if (hi - lo) >= 0.022 else None


def _measure_segment_radius(
    along: np.ndarray,
    across: np.ndarray,
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    *,
    fname: str,
) -> float:
    """Mide el radio real por cortes transversales hasta el primer borde vacío (sin sumar vecinos)."""
    if fname == "Thumb":
        lo_r, hi_r = 0.0080, 0.0120
    elif fname == "Pinky":
        lo_r, hi_r = 0.0060, 0.0095
    else:
        lo_r, hi_r = 0.0065, 0.0105

    dx, dy = p_end[0] - p_start[0], p_end[1] - p_start[1]
    seg_len = math.hypot(dx, dy)
    if len(along) < 20 or seg_len < 0.015:
        return 0.5 * (lo_r + hi_r)
    ux, uy = dx / seg_len, dy / seg_len
    rx, ry = along - p_start[0], across - p_start[1]
    proj = rx * ux + ry * uy
    lat = np.abs(-rx * uy + ry * ux)

    samples: list[float] = []
    bin_w = 0.0018
    for frac in (0.45, 0.60, 0.74):
        sl = (np.abs(proj - seg_len * frac) <= max(0.004, seg_len * 0.09)) & (lat <= 0.020)
        if int(sl.sum()) < 4:
            continue
        bins = np.floor(lat[sl] / bin_w).astype(int)
        present = set(bins.tolist())
        edge = 0
        while edge in present and edge < 12:
            edge += 1
        if edge > 0:
            samples.append(edge * bin_w)

    est = float(np.median(samples)) if samples else 0.5 * (lo_r + hi_r)
    return float(np.clip(est, lo_r, hi_r))


def _auto_bases_in_palm(
    along: np.ndarray,
    across: np.ndarray,
    tips: dict[str, tuple[float, float]],
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    """Coloca las 5 bases estrictamente dentro de la silueta real de la palma (nunca flotando)."""
    mid_tip_al = max(0.06, tips["Middle"][0])
    knuckle_al = min(max(0.032, mid_tip_al * 0.48), mid_tip_al - 0.026)

    # Medir el ancho real de la palma en la línea de nudillos (excluyendo el pulgar si sobresale).
    thumb_ac = tips["Thumb"][1]
    ac_lim = max(tips["Index"][1] + 0.012, 0.5 * (tips["Index"][1] + thumb_ac))
    span = _palm_span_at(along, across, knuckle_al, half_band=0.014, ac_limit=ac_lim)
    if span is None:
        span = _palm_span_at(along, across, knuckle_al * 0.80, half_band=0.016, ac_limit=ac_lim)

    four_ac_raw = [tips[f][1] for f in _FOUR_FINGERS]
    mean_four_ac = sum(four_ac_raw) / 4.0
    if span is not None:
        p_lo, p_hi = span
        # Margen de 7 mm respecto al filo de la palma para que meñique e índice nazcan bien apoyados.
        margin = min(0.007, 0.14 * (p_hi - p_lo))
        inner_lo, inner_hi = p_lo + margin, p_hi - margin
        raw_lo, raw_hi = min(four_ac_raw), max(four_ac_raw)
        raw_span = max(1e-4, raw_hi - raw_lo)
        # Reproyectar las 4 columnas dentro del tramo sólido de la palma conservando su proporción.
        mapped_ac = {
            fname: inner_lo + ((tips[fname][1] - raw_lo) / raw_span) * (inner_hi - inner_lo)
            for fname in _FOUR_FINGERS
        }
    else:
        mapped_ac = {fname: 0.72 * tips[fname][1] + 0.28 * mean_four_ac for fname in _FOUR_FINGERS}

    bases: dict[str, tuple[float, float]] = {}
    mids: dict[str, tuple[float, float]] = {}
    arch_off = {"Pinky": -0.007, "Ring": -0.001, "Middle": 0.003, "Index": -0.001}
    for fname in _FOUR_FINGERS:
        tip_al, tip_ac = tips[fname]
        b_al = min(max(0.026, knuckle_al + arch_off[fname]), max(0.020, tip_al - 0.024))
        b_ac = mapped_ac[fname]
        bases[fname] = (b_al, b_ac)
        mids[fname] = (0.48 * b_al + 0.52 * tip_al, 0.48 * b_ac + 0.52 * tip_ac)

    # Pulgar: raíz en el borde radial real de la palma (metida 4 mm adentro para fusión total).
    t_al, t_ac = tips["Thumb"]
    tb_al = max(0.012, min(knuckle_al * 0.55, t_al * 0.26))
    t_span = _palm_span_at(along, across, tb_al, half_band=0.015)
    if t_span is not None:
        tb_ac = t_span[1] - 0.005 if t_ac >= 0.0 else t_span[0] + 0.005
        if t_ac >= 0.0:
            tb_ac = min(tb_ac, t_ac * 0.65)
        else:
            tb_ac = max(tb_ac, t_ac * 0.65)
    else:
        tb_ac = max(0.014, t_ac * 0.44) if t_ac >= 0.0 else min(-0.014, t_ac * 0.44)
    tm_al = 0.46 * tb_al + 0.54 * t_al
    tm_ac = 0.44 * tb_ac + 0.56 * t_ac + (0.003 if t_ac >= 0.0 else -0.003)
    bases["Thumb"] = (tb_al, tb_ac)
    mids["Thumb"] = (tm_al, tm_ac)
    return bases, mids


def detect_hand_fingers(
    alpha: np.ndarray,
    layout: CharacterLayout,
    part: int,
    *,
    manual_guides: HandFingerGuides | None = None,
    manual_tips: dict[str, tuple[float, float]] | None = None,
) -> list[FingerSpec] | None:
    """Detecta los 5 dedos en la silueta 896px y aplica cualquier guía manual (base/medio/punta)."""
    wr_w, dir_src, up_src = _hand_frame(layout, part)
    along, across = _sample_hand_pixels_hi_res(alpha, layout, part)
    tips = _detect_tips_hi_res(along, across) or {}

    guides: HandFingerGuides = {}
    if manual_tips:
        for fname, uv in manual_tips.items():
            if fname in _ORDERED_FINGERS:
                guides.setdefault(fname, {})["tip"] = uv
    if manual_guides:
        for fname, roles in manual_guides.items():
            if fname in _ORDERED_FINGERS:
                guides.setdefault(fname, {}).update(roles)

    for fname, roles in guides.items():
        if "tip" in roles:
            tips[fname] = _uv_to_local(layout, wr_w, dir_src, up_src, roles["tip"])

    if len(tips) < 5:
        return None

    auto_bases, auto_mids = _auto_bases_in_palm(along, across, tips)
    resolved_base: dict[str, tuple[float, float]] = {}
    resolved_mid: dict[str, tuple[float, float]] = {}
    raw_radius: dict[str, float] = {}

    for fname in _ORDERED_FINGERS:
        tip = tips[fname]
        roles = guides.get(fname, {})
        base = (
            _uv_to_local(layout, wr_w, dir_src, up_src, roles["base"])
            if "base" in roles
            else auto_bases[fname]
        )
        if "mid" in roles:
            mid = _uv_to_local(layout, wr_w, dir_src, up_src, roles["mid"])
        elif "base" in roles:
            t = 0.52 if fname != "Thumb" else 0.54
            mid = (base[0] * (1.0 - t) + tip[0] * t, base[1] * (1.0 - t) + tip[1] * t)
        else:
            mid = auto_mids[fname]
        resolved_base[fname] = base
        resolved_mid[fname] = mid
        ref_start = mid if fname == "Thumb" else base
        raw_radius[fname] = _measure_segment_radius(along, across, ref_start, tip, fname=fname)

    # Limitar el radio de cada uno de los 4 dedos al espacio real entre nudillos vecinos.
    four_sorted = sorted(_FOUR_FINGERS, key=lambda n: resolved_base[n][1])
    for i, fname in enumerate(four_sorted):
        gaps = []
        if i > 0:
            gaps.append(math.hypot(
                resolved_base[fname][0] - resolved_base[four_sorted[i - 1]][0],
                resolved_base[fname][1] - resolved_base[four_sorted[i - 1]][1],
            ))
        if i + 1 < len(four_sorted):
            gaps.append(math.hypot(
                resolved_base[four_sorted[i + 1]][0] - resolved_base[fname][0],
                resolved_base[four_sorted[i + 1]][1] - resolved_base[fname][1],
            ))
        if gaps:
            raw_radius[fname] = min(raw_radius[fname], max(0.0055, 0.50 * min(gaps)))

    specs: list[FingerSpec] = []
    for fname in _ORDERED_FINGERS:
        base, mid, tip = resolved_base[fname], resolved_mid[fname], tips[fname]
        specs.append(
            FingerSpec(
                name=fname,
                base_local=base,
                mid_local=mid,
                tip_local=tip,
                radius_m=raw_radius[fname],
                base_uv=_point_uv(layout, wr_w, dir_src, up_src, base),
                mid_uv=_point_uv(layout, wr_w, dir_src, up_src, mid),
                tip_uv=_point_uv(layout, wr_w, dir_src, up_src, tip),
            )
        )
    return specs


def palm_trim_mask(
    mask: np.ndarray,
    posed_xy: np.ndarray,
    progress: np.ndarray,
    reach_m: np.ndarray,
    part: int,
    rest: dict[str, Joint],
    fingers: list[FingerSpec],
) -> np.ndarray:
    """Recorta solo los dedos 2D planos preservando intacta toda la palma y la membrana del pulgar."""
    prefix = "left" if part == L_ARM else "right"
    side = 1.0 if part == L_ARM else -1.0
    wx, wy, _ = rest[f"{prefix}Hand"]
    al = (posed_xy[:, 0] - wx) * side
    ac = posed_xy[:, 1] - wy

    by_name = {f.name: f for f in fingers}
    four = sorted((by_name[n] for n in _FOUR_FINGERS), key=lambda f: f.base_local[1])
    index_f = by_name["Index"]
    thumb_f = by_name["Thumb"]

    tb_al, tb_ac = thumb_f.base_local
    tt_al, tt_ac = thumb_f.tip_local
    tdx, tdy = tt_al - tb_al, tt_ac - tb_ac
    tlen = max(1e-4, math.hypot(tdx, tdy))
    tux, tuy = tdx / tlen, tdy / tlen

    # Arco continuo: Meñique -> Anular -> Medio -> Índice -> membrana -> base del Pulgar.
    # Cierra suavemente la membrana pulgar-índice sin dejar ni hueco ni rebaba junto al índice.
    th_cut_al = tb_al + 0.007 * tux
    th_cut_ac = tb_ac + 0.007 * tuy
    ix_edge_ac = index_f.base_local[1] + index_f.radius_m
    arc_pts = [(f.base_local[1], f.base_local[0] + 0.012) for f in four]
    if th_cut_ac > ix_edge_ac + 0.004:
        arc_pts.append((ix_edge_ac, index_f.base_local[0] + 0.008))
        arc_pts.append((th_cut_ac, th_cut_al))
    elif th_cut_ac > index_f.base_local[1] + 0.004:
        arc_pts.append((th_cut_ac, th_cut_al))
    arc_pts.sort(key=lambda p: p[0])

    arc_ac = np.array([p[0] for p in arc_pts], dtype=np.float64)
    arc_al = np.array([p[1] for p in arc_pts], dtype=np.float64)
    in_palm = al <= np.interp(ac, arc_ac, arc_al)

    # Recortar la silueta 2D del pulgar sin morder el lado interno de la membrana pulgar-índice.
    proj_t = (al - tb_al) * tux + (ac - tb_ac) * tuy
    nx, ny = -tuy, tux
    if (index_f.base_local[0] - tb_al) * nx + (index_f.base_local[1] - tb_ac) * ny > 0.0:
        nx, ny = -nx, -ny
    lat_out = (al - tb_al) * nx + (ac - tb_ac) * ny
    on_thumb = (
        (proj_t > 0.006)
        & (lat_out > -thumb_f.radius_m * 1.05)
        & (ac >= tb_ac - thumb_f.radius_m * 0.8)
    )
    in_palm = in_palm & ~on_thumb

    keep = (progress <= 2.02) | (reach_m >= 0.14) | in_palm
    trimmed = np.zeros_like(mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    trimmed[rows[keep], cols[keep]] = True
    return trimmed


def _unit_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-6 else fallback.copy()


def build_finger_capsules(
    part: int,
    layout: CharacterLayout,
    rest: dict[str, Joint],
    fingers: list[FingerSpec],
    pronation: float,
) -> HandFingerMesh:
    """Genera 5 cápsulas 3D cerradas por ambos extremos con raíces dirigidas al centro de la palma."""
    prefix = "left" if part == L_ARM else "right"
    side = 1.0 if part == L_ARM else -1.0
    wx, wy, _ = rest[f"{prefix}Hand"]
    arm_y = rest[f"{prefix}UpperArm"][1]
    wr_w, dir_src, up_src = _hand_frame(layout, part)
    hand_j = _JOINT_INDEX[f"{prefix}Hand"]

    ca, sa = math.cos(pronation), math.sin(pronation)
    thetas = np.linspace(0.0, 2.0 * math.pi, _RADIAL_SEGS + 1, dtype=np.float64)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    dorsal_ring = _smoothstep(sin_t, -0.25, 0.25).astype(np.float32)

    def to_3d(local_pt: tuple[float, float], y_palmar: float = 0.0) -> np.ndarray:
        px = wx + side * local_pt[0]
        dy = (wy + local_pt[1]) - arm_y
        return np.array([px, arm_y + dy * ca + y_palmar, dy * sa], dtype=np.float64)

    # Centro sólido de la palma: los anclajes enterrados (s < 0) siempre apuntan hacia aquí dentro.
    by_name = {f.name: f for f in fingers}
    four_bases = [by_name[n].base_local for n in _FOUR_FINGERS]
    palm_center_2d = (
        0.52 * sum(b[0] for b in four_bases) / 4.0,
        sum(b[1] for b in four_bases) / 4.0,
    )
    palm_center_3d = to_3d(palm_center_2d, 0.0)

    all_pos, all_nrm, all_uv, all_dorsal = [], [], [], []
    all_jnt, all_wgt, all_idx = [], [], []
    knuckles: dict[str, Joint] = {}
    vert_offset = 0
    n_rings_out = 0
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for f in fingers:
        is_thumb = f.name == "Thumb"
        y_drops = (0.0, -0.004, -0.007) if is_thumb else (0.0, 0.0, 0.0)
        p0 = to_3d(f.base_local, y_drops[0])
        p1 = to_3d(f.mid_local, y_drops[1])
        p2 = to_3d(f.tip_local, y_drops[2])

        knuckles[f"{prefix}{f.name}"] = (float(p0[0]), float(p0[1]), float(p0[2]))
        knuckles[f"{prefix}{f.name}Tip"] = (float(p1[0]), float(p1[1]), float(p1[2]))

        v1, v2 = p1 - p0, p2 - p1
        len1 = max(0.012, float(np.linalg.norm(v1)))
        len2 = max(0.012, float(np.linalg.norm(v2)))
        d1 = _unit_vec(v1, np.array([side, 0.0, 0.0], dtype=np.float64))
        d2 = _unit_vec(v2, d1)
        # Dirección de raíz hacia el interior de la palma (evita que s < 0 asome por el costado).
        to_palm_3d = _unit_vec(palm_center_3d - p0, -d1)
        d_root = _unit_vec(0.45 * (-d1) + 0.55 * to_palm_3d, to_palm_3d)
        total_len = len1 + len2

        r = f.radius_m
        r_cap = min(r * 0.92, len2 * 0.38)
        d2_body = max(0.005, len2 - r_cap)
        body_end = len1 + d2_body
        anchor = min(_PALM_ANCHOR_M, 0.75 * len1)

        s_vals = np.array(
            [
                -anchor,
                -0.42 * anchor,
                0.0,
                0.18 * len1,
                0.52 * len1,
                0.84 * len1,
                len1,
                len1 + 0.18 * d2_body,
                len1 + 0.48 * d2_body,
                len1 + 0.78 * d2_body,
                body_end,
                body_end + 0.42 * r_cap,
                body_end + 0.78 * r_cap,
                total_len,
            ],
            dtype=np.float64,
        )
        n_rings_out = len(s_vals)
        cap_t = np.clip((s_vals - body_end) / max(1e-5, r_cap), 0.0, 1.0)
        taper = 1.0 - 0.15 * np.clip(s_vals / max(1e-4, total_len), 0.0, 1.0)
        rad_scale = np.where(cap_t > 0.0, np.sqrt(np.maximum(0.0, 1.0 - cap_t * cap_t)), 1.0) * taper
        # Cerrar y afinar suavemente la raíz enterrada (cápsula estanca por ambos lados).
        rad_scale[0] = 0.08
        rad_scale[1] = 0.82
        rad_scale[-1] = 0.02

        n_cols = _RADIAL_SEGS + 1
        f_pos = np.empty((n_rings_out, n_cols, 3), dtype=np.float32)
        f_nrm = np.empty((n_rings_out, n_cols, 3), dtype=np.float32)
        f_uv = np.empty((n_rings_out, n_cols, 2), dtype=np.float32)
        f_dor = np.broadcast_to(dorsal_ring[None, :], (n_rings_out, n_cols)).copy()

        fj = _JOINT_INDEX[f"{prefix}{f.name}"]
        tj = _JOINT_INDEX[f"{prefix}{f.name}Tip"]
        w_prox = _smoothstep(s_vals, -0.005, 0.22 * len1).astype(np.float32)
        w_dist = _smoothstep(s_vals, len1 - 0.16 * len1, len1 + 0.20 * len2).astype(np.float32)

        f_jnt = np.zeros((n_rings_out, n_cols, 4), dtype=np.uint16)
        f_jnt[:, :, 0] = hand_j
        f_jnt[:, :, 1] = fj
        f_jnt[:, :, 2] = tj
        f_wgt = np.zeros((n_rings_out, n_cols, 4), dtype=np.float32)
        f_wgt[:, :, 0] = (1.0 - w_prox)[:, None]
        f_wgt[:, :, 1] = (w_prox * (1.0 - w_dist))[:, None]
        f_wgt[:, :, 2] = (w_prox * w_dist)[:, None]

        b2 = np.array(f.base_local, dtype=np.float64)
        m2 = np.array(f.mid_local, dtype=np.float64)
        t2 = np.array(f.tip_local, dtype=np.float64)
        pc2 = np.array(palm_center_2d, dtype=np.float64)
        d1_2d = m2 - b2
        d2_2d = t2 - m2
        d1_2d_u = d1_2d / max(1e-5, float(np.hypot(*d1_2d)))
        d2_2d_u = d2_2d / max(1e-5, float(np.hypot(*d2_2d)))
        to_pc2 = pc2 - b2
        to_pc2_u = to_pc2 / max(1e-5, float(np.hypot(*to_pc2)))
        root_2d_u = 0.45 * (-d1_2d_u) + 0.55 * to_pc2_u
        root_2d_u /= max(1e-5, float(np.hypot(*root_2d_u)))
        joint_blend = max(0.004, 0.18 * min(len1, len2))

        for ri, (s, rs, ct) in enumerate(zip(s_vals, rad_scale, cap_t, strict=True)):
            if s < 0.0:
                center = p0 + (-s) * d_root
                c2d = b2 + (-s) * root_2d_u
                tan = _unit_vec(-d_root, d1)
                tan2 = -root_2d_u
            elif s <= len1:
                frac = s / len1
                center = p0 + s * d1
                c2d = b2 + frac * d1_2d
                tb = float(_smoothstep(np.array([s]), len1 - joint_blend, len1 + joint_blend)[0])
                tan = _unit_vec((1.0 - tb) * d1 + tb * d2, d1)
                tan2 = (1.0 - tb) * d1_2d_u + tb * d2_2d_u
            else:
                frac = (s - len1) / len2
                center = p1 + (s - len1) * d2
                c2d = m2 + frac * d2_2d
                tb = float(_smoothstep(np.array([s]), len1 - joint_blend, len1 + joint_blend)[0])
                tan = _unit_vec((1.0 - tb) * d1 + tb * d2, d2)
                tan2 = (1.0 - tb) * d1_2d_u + tb * d2_2d_u

            up_proj = world_up - float(np.dot(world_up, tan)) * tan
            axis_up = _unit_vec(up_proj, world_up)
            axis_lat = _unit_vec(np.cross(axis_up, tan), np.array([0.0, 0.0, 1.0], dtype=np.float64))
            if float(axis_lat[2]) < 0.0:
                axis_lat = -axis_lat

            r_lat = r * rs
            r_up = r * 0.88 * rs
            off = (r_lat * cos_t)[:, None] * axis_lat + (r_up * sin_t)[:, None] * axis_up
            f_pos[ri] = (center + off).astype(np.float32)

            if ri == 0:
                nrm = np.broadcast_to(d_root[None, :], (n_cols, 3)).copy()
            elif ct > 0.0:
                radial_n = cos_t[:, None] * axis_lat + sin_t[:, None] * axis_up
                nrm = np.sqrt(max(0.0, 1.0 - ct * ct)) * radial_n + ct * tan[None, :]
            else:
                nrm = cos_t[:, None] * axis_lat + (sin_t / 0.88)[:, None] * axis_up
            nrm /= np.maximum(1e-6, np.linalg.norm(nrm, axis=1, keepdims=True))
            f_nrm[ri] = nrm.astype(np.float32)

            tan2 = tan2 / max(1e-5, float(np.hypot(*tan2)))
            lat_al, lat_ac = -tan2[1], tan2[0]
            if lat_ac < 0.0:
                lat_al, lat_ac = -lat_al, -lat_ac
            al_ring = c2d[0] + lat_al * (r_lat * 0.80 * cos_t)
            ac_ring = c2d[1] + lat_ac * (r_lat * 0.80 * cos_t)
            u_r, v_r = _local_to_front_uv(layout, wr_w, dir_src, up_src, al_ring, ac_ring)
            f_uv[ri, :, 0] = np.clip(u_r, 0.0, 1.0)
            f_uv[ri, :, 1] = np.clip(v_r, 0.0, 1.0)

        pos_flat = f_pos.reshape(-1, 3)
        nrm_flat = f_nrm.reshape(-1, 3)
        tris = []
        for ri in range(n_rings_out - 1):
            row0, row1 = ri * n_cols, (ri + 1) * n_cols
            for ci in range(_RADIAL_SEGS):
                a, b = row0 + ci, row0 + ci + 1
                c, d = row1 + ci, row1 + ci + 1
                tris.append((a, c, b))
                tris.append((b, c, d))
        tris_arr = np.array(tris, dtype=np.uint32)
        e1 = pos_flat[tris_arr[:, 1]] - pos_flat[tris_arr[:, 0]]
        e2 = pos_flat[tris_arr[:, 2]] - pos_flat[tris_arr[:, 0]]
        face_n = np.cross(e1, e2)
        avg_n = nrm_flat[tris_arr].mean(axis=1)
        if float(np.sum(face_n * avg_n)) < 0.0:
            tris_arr = tris_arr[:, [0, 2, 1]]

        all_pos.append(pos_flat)
        all_nrm.append(nrm_flat)
        all_uv.append(f_uv.reshape(-1, 2))
        all_dorsal.append(f_dor.reshape(-1))
        all_jnt.append(f_jnt.reshape(-1, 4))
        all_wgt.append(f_wgt.reshape(-1, 4))
        all_idx.append((tris_arr.ravel() + vert_offset).astype(np.uint32))
        vert_offset += len(pos_flat)

    return HandFingerMesh(
        positions=np.concatenate(all_pos, axis=0),
        normals=np.concatenate(all_nrm, axis=0),
        front_uv=np.concatenate(all_uv, axis=0),
        dorsal=np.concatenate(all_dorsal, axis=0),
        joints=np.concatenate(all_jnt, axis=0),
        weights=np.concatenate(all_wgt, axis=0),
        indices=np.concatenate(all_idx, axis=0),
        knuckles=knuckles,
        ring_grid=(len(fingers), n_rings_out, _RADIAL_SEGS + 1),
    )
