"""Dedos 3D volumétricos: una cápsula cerrada de 2 falanges por dedo, anclada en la palma.

Recibe los `FingerSpec` 2D que detecta `hand_rig` y construye, por dedo, 17 anillos de
12 lados a lo largo de base -> nudillo medio -> punta. La raíz se entierra hacia el centro de
la palma y engorda al salir de ella (el pulgar, a lo largo de su metacarpo), para fundirse con
la palma que `palm_shape` afina hasta ese mismo grosor; la punta se cierra con media esfera.
Cada vértice lleva pesos mano/falange proximal/falange distal y UV sobre la imagen frontal.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from curituber.avatar.hand_rig import FOUR_FINGERS, FingerSpec, hand_frame, local_to_front_uv
from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.parts import L_ARM
from curituber.avatar.rest_skeleton import Joint
from curituber.avatar.surface import smooth_normals
from curituber.core.math3d import smoothstep
from curituber.retarget.skeleton import CANONICAL_BONES

_JOINT_INDEX = {name: i for i, name in enumerate(CANONICAL_BONES)}
_RADIAL_SEGS = 12  # Lados de cada anillo de la cápsula
_PALM_ANCHOR_M = 0.018  # Anclaje interno dirigido hacia el centro de la palma
VERTICAL_RATIO = 0.88  # Grosor palma-dorso del dedo respecto a su ancho
ROOT_FLARE_UP = 1.30  # La raíz del dedo engorda hacia palma y dorso para fundirse con la palma
_ROOT_FLARE_LAT = 1.22  # …y hacia los lados, hasta casi tocar la raíz de los dedos vecinos
_FLARE_END = 0.45  # Fracción de la falange proximal donde el dedo ya tiene su grosor normal
# El primer tramo del pulgar (metacarpo) va metido en la carne de la palma: engorda más y más lejos.
_THUMB_FLARE = (1.5, 1.4, 0.85)  # (hacia los lados, hacia palma y dorso, hasta qué fracción)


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


def _unit_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-6 else fallback.copy()


def _ring_strip_triangles(n_rings: int, n_cols: int) -> np.ndarray:
    """Triángulos `(T, 3)` que cosen anillos consecutivos de `n_cols` vértices (2 por celda)."""
    a = (np.arange(n_rings - 1)[:, None] * n_cols + np.arange(n_cols - 1)[None, :]).ravel()
    b, c = a + 1, a + n_cols
    d = c + 1
    quads = np.stack([np.stack([a, c, b], axis=1), np.stack([b, c, d], axis=1)], axis=1)
    return quads.reshape(-1, 3).astype(np.uint32)


def _surface_normals(positions: np.ndarray, triangles: np.ndarray, n_cols: int) -> np.ndarray:
    """Normales de la superficie real (con la raíz ensanchada), sin costura en la columna 0."""
    normals = smooth_normals(positions, triangles).reshape(-1, n_cols, 3)
    seam = normals[:, 0] + normals[:, -1]
    seam /= np.maximum(1e-6, np.linalg.norm(seam, axis=1, keepdims=True))
    normals[:, 0] = normals[:, -1] = seam
    return normals.reshape(-1, 3)


def build_finger_capsules(
    part: int,
    layout: CharacterLayout,
    rest: dict[str, Joint],
    fingers: list[FingerSpec],
    pronation: float,
) -> HandFingerMesh:
    """Genera 5 cápsulas 3D cerradas por ambos extremos, con la raíz hundida hacia la palma."""
    prefix = "left" if part == L_ARM else "right"
    side = 1.0 if part == L_ARM else -1.0
    wx, wy, _ = rest[f"{prefix}Hand"]
    arm_y = rest[f"{prefix}UpperArm"][1]
    wr_w, dir_src, up_src = hand_frame(layout, part)
    hand_j = _JOINT_INDEX[f"{prefix}Hand"]

    ca, sa = math.cos(pronation), math.sin(pronation)
    thetas = np.linspace(0.0, 2.0 * math.pi, _RADIAL_SEGS + 1, dtype=np.float64)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    dorsal_ring = smoothstep(sin_t, -0.25, 0.25).astype(np.float32)

    def to_3d(local_pt: tuple[float, float], y_palmar: float = 0.0) -> np.ndarray:
        px = wx + side * local_pt[0]
        dy = (wy + local_pt[1]) - arm_y
        return np.array([px, arm_y + dy * ca + y_palmar, dy * sa], dtype=np.float64)

    # Centro sólido de la palma: los anclajes enterrados (s < 0) siempre apuntan hacia aquí dentro.
    by_name = {f.name: f for f in fingers}
    four_bases = [by_name[n].base_local for n in FOUR_FINGERS]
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
                -0.55 * anchor,
                -0.2 * anchor,
                0.0,
                0.12 * len1,
                0.26 * len1,
                0.42 * len1,
                0.62 * len1,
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
        rad_scale = (
            np.where(cap_t > 0.0, np.sqrt(np.maximum(0.0, 1.0 - cap_t * cap_t)), 1.0) * taper
        )
        # Cerrar y afinar suavemente la raíz enterrada (cápsula estanca por ambos lados).
        rad_scale[0] = 0.08
        rad_scale[1] = 0.86
        rad_scale[-1] = 0.02
        # Raíz ensanchada: el dedo nace de la palma como un abultamiento, no como un palito.
        lat_max, up_max, end = (
            _THUMB_FLARE if is_thumb else (_ROOT_FLARE_LAT, ROOT_FLARE_UP, _FLARE_END)
        )
        flare = 1.0 - smoothstep(s_vals, 0.0, end * len1)
        flare_lat = 1.0 + (lat_max - 1.0) * flare
        flare_up = 1.0 + (up_max - 1.0) * flare

        n_cols = _RADIAL_SEGS + 1
        f_pos = np.empty((n_rings_out, n_cols, 3), dtype=np.float32)
        centers = np.empty((n_rings_out, 3), dtype=np.float64)
        f_uv = np.empty((n_rings_out, n_cols, 2), dtype=np.float32)
        f_dor = np.broadcast_to(dorsal_ring[None, :], (n_rings_out, n_cols)).copy()

        fj = _JOINT_INDEX[f"{prefix}{f.name}"]
        tj = _JOINT_INDEX[f"{prefix}{f.name}Tip"]
        w_prox = smoothstep(s_vals, -0.005, 0.22 * len1).astype(np.float32)
        w_dist = smoothstep(s_vals, len1 - 0.16 * len1, len1 + 0.20 * len2).astype(np.float32)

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
        # Mezcla suave de la tangente entre falange proximal y distal alrededor del nudillo.
        knuckle_blend = smoothstep(s_vals, len1 - joint_blend, len1 + joint_blend)

        rings = zip(s_vals, rad_scale, flare_lat, flare_up, strict=True)
        for ri, (s, rs, fl_lat, fl_up) in enumerate(rings):
            if s < 0.0:
                center = p0 + (-s) * d_root
                c2d = b2 + (-s) * root_2d_u
                tan = _unit_vec(-d_root, d1)
                tan2 = -root_2d_u
            elif s <= len1:
                frac = s / len1
                center = p0 + s * d1
                c2d = b2 + frac * d1_2d
                tb = float(knuckle_blend[ri])
                tan = _unit_vec((1.0 - tb) * d1 + tb * d2, d1)
                tan2 = (1.0 - tb) * d1_2d_u + tb * d2_2d_u
            else:
                frac = (s - len1) / len2
                center = p1 + (s - len1) * d2
                c2d = m2 + frac * d2_2d
                tb = float(knuckle_blend[ri])
                tan = _unit_vec((1.0 - tb) * d1 + tb * d2, d2)
                tan2 = (1.0 - tb) * d1_2d_u + tb * d2_2d_u

            up_proj = world_up - float(np.dot(world_up, tan)) * tan
            axis_up = _unit_vec(up_proj, world_up)
            axis_lat = _unit_vec(
                np.cross(axis_up, tan), np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            if float(axis_lat[2]) < 0.0:
                axis_lat = -axis_lat

            r_lat = r * rs * fl_lat
            r_up = r * VERTICAL_RATIO * rs * fl_up
            off = (r_lat * cos_t)[:, None] * axis_lat + (r_up * sin_t)[:, None] * axis_up
            f_pos[ri] = (center + off).astype(np.float32)

            centers[ri] = center

            tan2 = tan2 / max(1e-5, float(np.hypot(*tan2)))
            lat_al, lat_ac = -tan2[1], tan2[0]
            if lat_ac < 0.0:
                lat_al, lat_ac = -lat_al, -lat_ac
            al_ring = c2d[0] + lat_al * (r_lat * 0.80 * cos_t)
            ac_ring = c2d[1] + lat_ac * (r_lat * 0.80 * cos_t)
            u_r, v_r = local_to_front_uv(layout, wr_w, dir_src, up_src, al_ring, ac_ring)
            f_uv[ri, :, 0] = np.clip(u_r, 0.0, 1.0)
            f_uv[ri, :, 1] = np.clip(v_r, 0.0, 1.0)

        pos_flat = f_pos.reshape(-1, 3)
        tris_arr = _ring_strip_triangles(n_rings_out, n_cols)
        e1 = pos_flat[tris_arr[:, 1]] - pos_flat[tris_arr[:, 0]]
        e2 = pos_flat[tris_arr[:, 2]] - pos_flat[tris_arr[:, 0]]
        outward = pos_flat - np.repeat(centers, n_cols, axis=0)
        if float(np.sum(np.cross(e1, e2) * outward[tris_arr].mean(axis=1))) < 0.0:
            tris_arr = tris_arr[:, [0, 2, 1]]
        nrm_flat = _surface_normals(pos_flat, tris_arr, n_cols)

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
