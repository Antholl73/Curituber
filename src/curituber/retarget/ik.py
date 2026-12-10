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
