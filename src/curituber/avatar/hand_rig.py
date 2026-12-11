"""Detección de dedos en alta resolución y generación de dedos 3D volumétricos (cápsulas).

Sobre la rejilla del cuerpo (~7.6 mm/celda) los dedos miden solo 2 celdas y quedan planos.
Aquí se detectan sobre la silueta original (896 px) —o desde puntos manuales—, se recorta
la palma limpiamente en los nudillos y se generan 5 cápsulas 3D cerradas con 2 falanges y
textura real de palma (frente) y dorso (espalda).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.parts import L_ARM
from curituber.avatar.rest_skeleton import Joint
from curituber.retarget.skeleton import CANONICAL_BONES

_JOINT_INDEX = {name: i for i, name in enumerate(CANONICAL_BONES)}
_ORDERED_FINGERS = ("Pinky", "Ring", "Middle", "Index", "Thumb")
_MIN_TIP_DIST_M = 0.072
_MAX_HAND_REACH_M = 0.24
_MIN_PEAKS = 3
_RADIAL_SEGS = 12
_PALM_ANCHOR_M = 0.018  # Cuánto se ancla cada cápsula dentro de la palma para evitar huecos


@dataclass(frozen=True)
class FingerSpec:
    """Geometría 2D (en espacio local de muñeca antes de pronar) y grosor real de un dedo."""

    name: str  # "Thumb" | "Index" | "Middle" | "Ring" | "Pinky"
    angle_deg: float
    dist_m: float
    mcp_m: float
    pip_m: float
    radius_m: float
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
    knuckles: dict[str, Joint]  # Pivotes 3D MCP y PIP ya pronados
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

    # Conservar solo el componente conectado de la muñeca (descarta torso/piernas cercanos).
    n_lbl, labels = cv2.connectedComponents(crop, connectivity=8)
    if n_lbl > 2:
        lx, ly = int(np.clip(cx - x0, 0, crop.shape[1] - 1)), int(np.clip(cy - y0, 0, crop.shape[0] - 1))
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


def _detect_rays_hi_res(along: np.ndarray, across: np.ndarray) -> dict[str, tuple[float, float]] | None:
    """Detecta los 5 rayos `(ángulo_deg, largo_m)` con resolución de 2° sobre la mano 896px."""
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

    # Suavizado ligero de 3 bins para evitar dientes de sierra de 1 píxel.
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

    return dict(zip(_ORDERED_FINGERS, (*four[:4], thumb), strict=True))


def _measure_finger_radius(
    along: np.ndarray, across: np.ndarray, ang_deg: float, dist: float, *, is_thumb: bool
) -> float:
    """Mide el radio real (semiancho en metros) de un dedo sobre la silueta de alta resolución."""
    lo_r, hi_r = (0.0095, 0.0155) if is_thumb else (0.0075, 0.0135)
    if len(along) < 20:
        return 0.5 * (lo_r + hi_r)
    rad = math.radians(ang_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    proj = along * ux + across * uy
    lat = np.abs(-along * uy + across * ux)
    band = (proj >= dist * (0.52 if is_thumb else 0.58)) & (proj <= dist * 0.84) & (lat <= 0.022)
    if int(band.sum()) < 8:
        return 0.5 * (lo_r + hi_r)
    # Contar grosor contiguo cerca del eje para no sumar dedos vecinos.
    sorted_lat = np.sort(lat[band])
    gaps = np.diff(sorted_lat)
    split = np.flatnonzero(gaps > 0.0045)
    core = sorted_lat[: split[0] + 1] if len(split) else sorted_lat
    est = float(np.percentile(core, 92)) if len(core) else 0.009
    return float(np.clip(est, lo_r, hi_r))


def detect_hand_fingers(
    alpha: np.ndarray,
    layout: CharacterLayout,
    part: int,
    *,
    manual_tips: dict[str, tuple[float, float]] | None = None,
) -> list[FingerSpec] | None:
    """Detecta los 5 dedos en la silueta de alta resolución (o usa las puntas manuales)."""
    wr_w, dir_src, up_src = _hand_frame(layout, part)
    along, across = _sample_hand_pixels_hi_res(alpha, layout, part)
    rays = _detect_rays_hi_res(along, across) or {}

    if manual_tips:
        for fname, (u, v) in manual_tips.items():
            if fname not in _ORDERED_FINGERS:
                continue
            wx, wy = layout.to_world_xy(u, v)
            rx, ry = wx - wr_w[0], wy - wr_w[1]
            al = float(rx * dir_src[0] + ry * dir_src[1])
            ac = float(rx * up_src[0] + ry * up_src[1])
            dist = max(0.055, math.hypot(al, ac))
            rays[fname] = (math.degrees(math.atan2(ac, max(1e-4, al))), dist)

    if len(rays) < 5:
        return None

    specs: list[FingerSpec] = []
    for fname in _ORDERED_FINGERS:
        ang_deg, dist = rays[fname]
        is_thumb = fname == "Thumb"
        mcp_m = dist * (0.36 if is_thumb else 0.48)
        pip_m = dist * (0.68 if is_thumb else 0.74)
        rad = math.radians(ang_deg)
        tip_u, tip_v = _local_to_front_uv(
            layout,
            wr_w,
            dir_src,
            up_src,
            np.array([math.cos(rad) * dist]),
            np.array([math.sin(rad) * dist]),
        )
        radius = _measure_finger_radius(along, across, ang_deg, dist, is_thumb=is_thumb)
        specs.append(
            FingerSpec(
                name=fname,
                angle_deg=ang_deg,
                dist_m=dist,
                mcp_m=mcp_m,
                pip_m=pip_m,
                radius_m=radius,
                tip_uv=(float(np.clip(tip_u[0], 0.0, 1.0)), float(np.clip(tip_v[0], 0.0, 1.0))),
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
    """Recorta los dedos planos 2D más allá de los nudillos para dejar una palma limpia y sólida."""
    prefix = "left" if part == L_ARM else "right"
    side = 1.0 if part == L_ARM else -1.0
    wx, wy, _ = rest[f"{prefix}Hand"]
    al = (posed_xy[:, 0] - wx) * side
    ac = posed_xy[:, 1] - wy

    # Arco suave de nudillos ordenado de Meñique (-Y) a Pulgar (+Y).
    arc = sorted(
        (math.sin(math.radians(f.angle_deg)) * f.mcp_m, math.cos(math.radians(f.angle_deg)) * f.mcp_m)
        for f in fingers
    )
    arc_ac = np.array([p[0] for p in arc], dtype=np.float64)
    arc_al = np.array([p[1] for p in arc], dtype=np.float64)
    cutoff = np.interp(ac, arc_ac, arc_al) + 0.008  # +8mm de solape suave sobre el anclaje

    keep = (progress <= 2.02) | (reach_m >= 0.14) | (al <= cutoff)
    trimmed = np.zeros_like(mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    trimmed[rows[keep], cols[keep]] = True
    return trimmed


def build_finger_capsules(
    part: int,
    layout: CharacterLayout,
    rest: dict[str, Joint],
    fingers: list[FingerSpec],
    pronation: float,
) -> HandFingerMesh:
    """Genera 5 cápsulas 3D cilíndricas cerradas con 2 falanges ya en pose T pronada."""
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

    all_pos, all_nrm, all_uv, all_dorsal = [], [], [], []
    all_jnt, all_wgt, all_idx = [], [], []
    knuckles: dict[str, Joint] = {}
    vert_offset = 0
    n_rings_out = 0

    for f in fingers:
        rad = math.radians(f.angle_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        length = max(0.025, f.dist_m - f.mcp_m)
        r = f.radius_m
        r_cap = min(r * 0.92, length * 0.30)

        # Pivotes 3D MCP y PIP ya pronados alrededor de +X (arm_y, 0).
        for suffix, dist_j in (("", f.mcp_m), ("Tip", f.pip_m)):
            px = wx + side * (ux * dist_j)
            dy = (wy + uy * dist_j) - arm_y
            knuckles[f"{prefix}{f.name}{suffix}"] = (px, arm_y + dy * ca, dy * sa)

        # Estaciones longitudinales s desde dentro de la palma hasta la punta redondeada.
        body_end = max(0.008, length - r_cap)
        s_vals = np.array(
            [
                -_PALM_ANCHOR_M,
                -0.006,
                0.0,
                0.22 * body_end,
                0.45 * body_end,
                0.68 * body_end,
                0.86 * body_end,
                body_end,
                body_end + 0.45 * r_cap,
                body_end + 0.82 * r_cap,
                length,
            ],
            dtype=np.float64,
        )
        n_rings_out = len(s_vals)
        # Perfil radial: ligero estrechamiento hacia la punta y cúpula hemisférica final.
        cap_t = np.clip((s_vals - body_end) / max(1e-5, r_cap), 0.0, 1.0)
        taper = 1.0 - 0.16 * np.clip(s_vals / max(1e-4, length), 0.0, 1.0)
        # En la base enterrada dentro de la palma no estrechar de golpe para sellar bien.
        rad_scale = np.where(cap_t > 0.0, np.sqrt(np.maximum(0.0, 1.0 - cap_t * cap_t)), 1.0) * taper
        # En el último anillo (ápice) dejar radio mínimo para que las normales sean finitas.
        rad_scale[-1] = 0.02

        # Base 3D del cilindro ya pronado: eje del dedo en XZ, dorsal en +Y, lateral hacia +pulgar.
        p0 = np.array(knuckles[f"{prefix}{f.name}"], dtype=np.float64)
        p1_x = wx + side * (ux * f.dist_m)
        p1_dy = (wy + uy * f.dist_m) - arm_y
        p1 = np.array([p1_x, arm_y + p1_dy * ca, p1_dy * sa], dtype=np.float64)
        axis_a = p1 - p0
        axis_a /= max(1e-6, float(np.linalg.norm(axis_a)))
        axis_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis_lat = np.cross(axis_up, axis_a)
        axis_lat /= max(1e-6, float(np.linalg.norm(axis_lat)))
        if float(axis_lat[2]) < 0.0:
            axis_lat = -axis_lat

        # Dirección lateral en 2D local (along, across) hacia +across (pulgar).
        lat_al, lat_ac = -uy, ux
        if lat_ac < 0.0:
            lat_al, lat_ac = -lat_al, -lat_ac

        n_cols = _RADIAL_SEGS + 1
        f_pos = np.empty((n_rings_out, n_cols, 3), dtype=np.float32)
        f_nrm = np.empty((n_rings_out, n_cols, 3), dtype=np.float32)
        f_uv = np.empty((n_rings_out, n_cols, 2), dtype=np.float32)
        f_dor = np.broadcast_to(dorsal_ring[None, :], (n_rings_out, n_cols)).copy()

        fj = _JOINT_INDEX[f"{prefix}{f.name}"]
        tj = _JOINT_INDEX[f"{prefix}{f.name}Tip"]
        t_norm = s_vals / max(1e-4, length)
        w_prox = _smoothstep(t_norm, -0.05, 0.22).astype(np.float32)
        w_dist = _smoothstep(t_norm, 0.36, 0.64).astype(np.float32)

        f_jnt = np.zeros((n_rings_out, n_cols, 4), dtype=np.uint16)
        f_jnt[:, :, 0] = hand_j
        f_jnt[:, :, 1] = fj
        f_jnt[:, :, 2] = tj
        f_wgt = np.zeros((n_rings_out, n_cols, 4), dtype=np.float32)
        f_wgt[:, :, 0] = (1.0 - w_prox)[:, None]
        f_wgt[:, :, 1] = (w_prox * (1.0 - w_dist))[:, None]
        f_wgt[:, :, 2] = (w_prox * w_dist)[:, None]

        for ri, (s, rs, ct) in enumerate(zip(s_vals, rad_scale, cap_t, strict=True)):
            center = p0 + s * axis_a
            r_lat = r * rs
            r_up = r * 0.88 * rs  # Ligeramente ovalado palma-dorso como un dedo humano real
            off = (r_lat * cos_t)[:, None] * axis_lat + (r_up * sin_t)[:, None] * axis_up
            f_pos[ri] = (center + off).astype(np.float32)

            if ct > 0.0:
                radial_n = cos_t[:, None] * axis_lat + sin_t[:, None] * axis_up
                nrm = np.sqrt(max(0.0, 1.0 - ct * ct)) * radial_n + ct * axis_a[None, :]
            else:
                nrm = cos_t[:, None] * axis_lat + (sin_t / 0.88)[:, None] * axis_up
            nrm /= np.maximum(1e-6, np.linalg.norm(nrm, axis=1, keepdims=True))
            f_nrm[ri] = nrm.astype(np.float32)

            # Proyección exacta de cada punto del cilindro al píxel de la imagen frontal.
            al_ring = ux * (f.mcp_m + s) + lat_al * (r_lat * 0.82 * cos_t)
            ac_ring = uy * (f.mcp_m + s) + lat_ac * (r_lat * 0.82 * cos_t)
            u_r, v_r = _local_to_front_uv(layout, wr_w, dir_src, up_src, al_ring, ac_ring)
            f_uv[ri, :, 0] = np.clip(u_r, 0.0, 1.0)
            f_uv[ri, :, 1] = np.clip(v_r, 0.0, 1.0)

        # Triángulos con orientación verificada hacia fuera (nunca invertidos en izq ni der).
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
