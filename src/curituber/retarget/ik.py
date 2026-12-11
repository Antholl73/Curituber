"""Primitivas de cinemática inversa analítica (IK 2-huesos) y anticolisión 3D."""

from __future__ import annotations

import math
import numpy as np

from curituber.core.math3d import (
    normalize,
    quat_conj,
    quat_from_two_vectors,
    quat_identity,
    quat_mul,
    quat_normalize,
    quat_rotate_vec,
    quat_slerp,
)


def mp_world_to_gl(pt: np.ndarray) -> np.ndarray:
    """Convierte punto de MediaPipe world (+Y abajo, -Z frente) a OpenGL (+Y arriba, +Z frente)."""
    return np.array([float(pt[0]), -float(pt[1]), -float(pt[2])], dtype=np.float32)


def solve_aim_local(
    parent_world_rot: np.ndarray,
    rest_dir_world: np.ndarray,
    target_dir_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (local_rot, world_rot) alineando `rest_dir_world` con `target_dir_world`."""
    cur_dir = quat_rotate_vec(parent_world_rot, rest_dir_world)
    q_delta = quat_from_two_vectors(cur_dir, target_dir_world)
    world_rot = quat_normalize(quat_mul(q_delta, parent_world_rot))
    local_rot = quat_normalize(quat_mul(quat_conj(parent_world_rot), world_rot))
    return local_rot, world_rot


def solve_limb_chain(
    parent_world_rot: np.ndarray,
    upper_rest_dir: np.ndarray,
    lower_rest_dir: np.ndarray,
    upper_target_dir: np.ndarray | None,
    lower_target_dir: np.ndarray | None,
    idle_upper_local: np.ndarray,
    idle_lower_local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resuelve cadena de 2 segmentos (ej. brazo/antebrazo o muslo/pantorrilla)."""
    if upper_target_dir is None:
        upper_local = idle_upper_local
        upper_world = quat_normalize(quat_mul(parent_world_rot, upper_local))
    else:
        upper_local, upper_world = solve_aim_local(
            parent_world_rot, upper_rest_dir, upper_target_dir
        )

    if lower_target_dir is None:
        lower_local = idle_lower_local
        lower_world = quat_normalize(quat_mul(upper_world, lower_local))
    else:
        lower_local, lower_world = solve_aim_local(
            upper_world, lower_rest_dir, lower_target_dir
        )

    return upper_local, lower_local, lower_world


def hand_target_rotation(
    hand_world: np.ndarray,
    parent_world_rot: np.ndarray,
    rest_dir_world: np.ndarray,
    is_left: bool,
) -> np.ndarray:
    """Calcula rotación local de la muñeca/mano usando dirección y plano de palma."""
    wrist = mp_world_to_gl(hand_world[0])
    mid_mcp = mp_world_to_gl(hand_world[9])
    idx_mcp = mp_world_to_gl(hand_world[5])
    pinky_mcp = mp_world_to_gl(hand_world[17])

    forward = normalize(mid_mcp - wrist)
    if float(np.linalg.norm(forward)) < 1e-4:
        return quat_identity()

    local_aim, world_aim = solve_aim_local(parent_world_rot, rest_dir_world, forward)

    palm_side = normalize(idx_mcp - pinky_mcp)
    palm_normal = normalize(np.cross(forward, palm_side))
    if not is_left:
        palm_normal = -palm_normal
    if float(np.linalg.norm(palm_normal)) < 1e-4:
        return local_aim

    cur_palm = quat_rotate_vec(world_aim, np.array([0.0, -1.0, 0.0], dtype=np.float32))
    cur_proj = normalize(cur_palm - float(np.dot(cur_palm, forward)) * forward)
    tgt_proj = normalize(palm_normal - float(np.dot(palm_normal, forward)) * forward)
    if float(np.linalg.norm(cur_proj)) < 1e-4 or float(np.linalg.norm(tgt_proj)) < 1e-4:
        return local_aim

    twist_world = quat_from_two_vectors(cur_proj, tgt_proj)
    full_world = quat_normalize(quat_mul(twist_world, world_aim))
    return quat_normalize(quat_mul(quat_conj(parent_world_rot), full_world))


def split_axial_twist(
    local_rot: np.ndarray,
    axis: np.ndarray,
    fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Reparte la torsión axial de una muñeca entre antebrazo y mano sin alterar su pose final."""
    u = normalize(axis)
    if float(np.linalg.norm(u)) < 1e-4:
        return quat_identity(), local_rot
    q = quat_normalize(local_rot)
    if float(q[3]) < 0.0:
        q = -q
    proj = float(np.dot(q[:3], u)) * u
    q_twist = np.array([proj[0], proj[1], proj[2], float(q[3])], dtype=np.float32)
    norm = float(np.linalg.norm(q_twist))
    if norm < 1e-6:
        return quat_identity(), q
    q_twist /= norm
    q_parent = quat_slerp(quat_identity(), q_twist, float(np.clip(fraction, 0.0, 1.0)))
    q_child = quat_normalize(quat_mul(quat_conj(q_parent), q))
    return q_parent, q_child


def _bend_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ángulo de flexión en grados en el vértice `b` (0° = recto, 90° = doblado a escuadra)."""
    v1 = normalize(b - a)
    v2 = normalize(c - b)
    if float(np.linalg.norm(v1)) < 1e-4 or float(np.linalg.norm(v2)) < 1e-4:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2), -1.0, 1.0))))


_NEUTRAL_FINGER_SPLAY_DEG: dict[str, float] = {
    "Index": 8.0,
    "Middle": 0.0,
    "Ring": -6.0,
    "Pinky": -14.0,
}


def estimate_finger_poses(hand_world: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Calcula `(curl_base, curl_punta, apertura_deg)` para cada uno de los 5 dedos.

    Combina ángulos 3D por articulación con razones de distancia (inmunes al escorzo en Z
    cuando cierras el puño mirando a cámara) y proyección en el plano de la palma para splay.
    """
    wrist = hand_world[0]
    palm_size = float(np.linalg.norm(hand_world[9] - wrist))
    if palm_size < 1e-4:
        return {name: (0.0, 0.0, 0.0) for name in ("Thumb", "Index", "Middle", "Ring", "Pinky")}

    forward = normalize(hand_world[9] - wrist)
    raw_rad = hand_world[5] - hand_world[17]
    radial = normalize(raw_rad - float(np.dot(raw_rad, forward)) * forward)
    palm_n = normalize(np.cross(forward, radial))
    has_plane = (
        float(np.linalg.norm(forward)) > 1e-4
        and float(np.linalg.norm(radial)) > 1e-4
        and float(np.linalg.norm(palm_n)) > 1e-4
    )

    poses: dict[str, tuple[float, float, float]] = {}
    for name, mcp, pip, dip, tip in (
        ("Index", 5, 6, 7, 8),
        ("Middle", 9, 10, 11, 12),
        ("Ring", 13, 14, 15, 16),
        ("Pinky", 17, 18, 19, 20),
    ):
        p_mcp, p_pip, p_dip, p_tip = (
            hand_world[mcp],
            hand_world[pip],
            hand_world[dip],
            hand_world[tip],
        )
        fdir = normalize(p_pip - p_mcp)
        if has_plane and float(np.linalg.norm(fdir)) > 1e-4:
            # Flexión MCP en el plano sagital (forward, palm_n): inmune al abanico lateral de la palma.
            bend_mcp = math.degrees(
                math.atan2(abs(float(np.dot(fdir, palm_n))), float(np.dot(fdir, forward)))
            )
        else:
            bend_mcp = _bend_angle_deg(wrist, p_mcp, p_pip)
        bend_pip = _bend_angle_deg(p_mcp, p_pip, p_dip)
        bend_dip = _bend_angle_deg(p_pip, p_dip, p_tip)

        # Razón de cuerda y distancia a muñeca: detecta cierre completo incluso de frente en Z.
        seg_len = (
            float(np.linalg.norm(p_pip - p_mcp))
            + float(np.linalg.norm(p_dip - p_pip))
            + float(np.linalg.norm(p_tip - p_dip))
        )
        chord_ratio = float(np.linalg.norm(p_tip - p_mcp)) / max(1e-4, seg_len)
        chord_curl = float(np.clip((0.90 - chord_ratio) / 0.38, 0.0, 1.0))
        wrist_ratio = float(np.linalg.norm(p_tip - wrist)) / palm_size
        wrist_curl = float(np.clip((1.60 - wrist_ratio) / 0.50, 0.0, 1.0))

        mcp_ang_curl = float(np.clip((bend_mcp - 12.0) / 72.0, 0.0, 1.0))
        pip_ang_curl = float(np.clip((0.65 * bend_pip + 0.35 * bend_dip - 12.0) / 76.0, 0.0, 1.0))
        prox_curl = max(mcp_ang_curl, 0.92 * chord_curl, 0.95 * wrist_curl)
        dist_curl = max(pip_ang_curl, chord_curl, 0.92 * wrist_curl)

        splay_deg = 0.0
        if has_plane:
            fdir = normalize(p_pip - p_mcp)
            if float(np.linalg.norm(fdir)) > 1e-4:
                fwd_c = float(np.dot(fdir, forward))
                rad_c = float(np.dot(fdir, radial))
                raw_deg = math.degrees(math.atan2(rad_c, max(0.15, fwd_c)))
                splay_deg = float(
                    np.clip(raw_deg - _NEUTRAL_FINGER_SPLAY_DEG[name], -18.0, 18.0)
                ) * (1.0 - prox_curl)
        poses[name] = (prox_curl, dist_curl, splay_deg)

    # Pulgar 2-DOF: oposición en base (CMC/MCP) + flexión en punta (IP) + abducción radial.
    p_cmc, p_mcp, p_ip, p_tip = hand_world[1], hand_world[2], hand_world[3], hand_world[4]
    base_bend = float(np.clip((_bend_angle_deg(p_cmc, p_mcp, p_ip) - 14.0) / 56.0, 0.0, 1.0))
    tip_bend = float(np.clip((_bend_angle_deg(p_mcp, p_ip, p_tip) - 14.0) / 62.0, 0.0, 1.0))
    reach_pinky = float(np.linalg.norm(p_tip - hand_world[17])) / palm_size
    opp_curl = float(np.clip((1.12 - reach_pinky) / 0.48, 0.0, 1.0))
    thumb_prox = float(np.clip(max(0.50 * base_bend + 0.50 * opp_curl, 0.95 * opp_curl), 0.0, 1.0))
    thumb_dist = float(np.clip(max(tip_bend, 0.80 * opp_curl), 0.0, 1.0))

    thumb_splay = 0.0
    if has_plane:
        tdir = normalize(p_tip - p_cmc)
        if float(np.linalg.norm(tdir)) > 1e-4:
            rad_t = float(np.dot(tdir, radial))
            fwd_t = float(np.dot(tdir, forward))
            raw_t = math.degrees(math.atan2(rad_t, max(0.15, fwd_t)))
            thumb_splay = float(np.clip(raw_t - 36.0, -16.0, 22.0)) * (1.0 - thumb_prox)
    poses["Thumb"] = (thumb_prox, thumb_dist, thumb_splay)
    return poses


def estimate_finger_curls(hand_world: np.ndarray) -> dict[str, float]:
    """Estima la flexión individual [0=estirado, 1=cerrado] de los 5 dedos desde 21 landmarks 3D."""
    poses = estimate_finger_poses(hand_world)
    return {name: 0.55 * prox + 0.45 * dist for name, (prox, dist, _) in poses.items()}


def solve_two_bone_ik(
    shoulder_pos: np.ndarray,
    wrist_target: np.ndarray,
    elbow_hint_dir: np.ndarray,
    upper_len: float = 0.26,
    lower_len: float = 0.24,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula (u_dir, l_dir) mediante IK analítico de 2 huesos desde hombro hasta muñeca."""
    to_target = wrist_target - shoulder_pos
    dist = float(np.linalg.norm(to_target))
    min_d = abs(upper_len - lower_len) + 0.02
    max_d = upper_len + lower_len - 0.005
    d_clamped = float(np.clip(dist, min_d, max_d))
    dir_st = (
        normalize(to_target)
        if dist > 1e-4
        else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    )

    cos_alpha = float(
        np.clip(
            (upper_len * upper_len + d_clamped * d_clamped - lower_len * lower_len)
            / (2.0 * upper_len * d_clamped),
            -1.0,
            1.0,
        )
    )
    sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))

    bend_dir = elbow_hint_dir - float(np.dot(elbow_hint_dir, dir_st)) * dir_st
    if float(np.linalg.norm(bend_dir)) < 1e-4:
        bend_dir = np.cross(dir_st, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        if float(np.linalg.norm(bend_dir)) < 1e-4:
            bend_dir = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    bend_dir = normalize(bend_dir)

    elbow_pos = (
        shoulder_pos
        + dir_st * (upper_len * cos_alpha)
        + bend_dir * (upper_len * sin_alpha)
    )
    target_clamped = shoulder_pos + dir_st * d_clamped
    u_dir = normalize(elbow_pos - shoulder_pos)
    l_dir = normalize(target_clamped - elbow_pos)
    return u_dir, l_dir


def shoulder_pivot_world(
    chest_center: np.ndarray,
    chest_world: np.ndarray,
    clav_world: np.ndarray,
    clav_sign: float,
) -> np.ndarray:
    """Calcula posición 3D del hombro respetando el pivote clavicular del maniquí."""
    clav_base = chest_center + quat_rotate_vec(
        chest_world, np.array([clav_sign * 0.055, 0.085, 0.0], dtype=np.float32)
    )
    return clav_base + quat_rotate_vec(
        clav_world, np.array([clav_sign * 0.125, -0.005, 0.0], dtype=np.float32)
    )


def push_out_of_sphere(
    point: np.ndarray,
    center: np.ndarray,
    radius: float,
    front_dir: np.ndarray,
    prefer_back: bool = False,
) -> np.ndarray:
    """Desplaza `point` fuera de la esfera de colisión hacia frente (+Z) o nuca (-Z)."""
    diff = point - center
    dist = float(np.linalg.norm(diff))
    if dist >= radius:
        return point

    bias_dir = -front_dir if prefer_back else front_dir
    n = normalize(diff) if dist > 1e-4 else bias_dir.copy()
    if float(np.dot(n, bias_dir)) < 0.35:
        n = normalize(n + 0.65 * bias_dir)
    return center + n * radius
