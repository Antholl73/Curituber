"""Estimación 3D de muñeca guiada por 2D, escala de palma (Z), coronilla y nuca."""

from __future__ import annotations

import math

import numpy as np

from curituber.core.filters import OneEuroFilter
from curituber.core.math3d import normalize, quat_rotate_vec
from curituber.core.topology import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.core.types import CalibrationState, TrackingFrame
from curituber.retarget.ik import mp_world_to_gl

# Pares rígidos de palma/nudillos (invariantes al abrir o cerrar dedos) para estimar escala Z.
_PALM_DEPTH_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 9),
    (5, 17),
    (0, 5),
    (0, 17),
    (5, 9),
    (9, 17),
)


def _crown_cushion_dy(raw_dy: float, target_dx: float) -> float:
    """Ajusta suavemente la zona coronilla/pelo sobre la cabeza plana del maniquí."""
    if raw_dy <= 0.325:
        return raw_dy
    center_w = float(np.clip(1.0 - max(0.0, abs(target_dx) - 0.10) / 0.10, 0.0, 1.0))
    if center_w <= 1e-4:
        return raw_dy

    excess = raw_dy - 0.325
    crown_span = 0.130  # ~0.325..0.455: zona típica de pelo/coronilla + palma sobre cabeza
    mannequin_span = 0.042  # mapea hasta ~1.727m (descansando sobre el tope 1.705m)
    if excess <= crown_span:
        cushioned = 0.325 + excess * (mannequin_span / crown_span)
    else:
        cushioned = 0.325 + mannequin_span + (excess - crown_span)
    return (1.0 - center_w) * raw_dy + center_w * cushioned


def _estimate_vertical_face_dy(
    frame: TrackingFrame,
    sh_mid_2d: np.ndarray,
    target_y_2d: float,
    target_dx: float,
    x_scale: float,
) -> float:
    """Mapea altura 2D a metros sobre sh_mid_3d evitando extrapolación sobre boca/frente."""
    sh_y = float(sh_mid_2d[1])
    if (frame.face_detected or frame.face_pose_confidence > 0.1) and float(
        np.max(np.abs(frame.face_image[:18]))
    ) > 1e-4:
        mouth_y = float(np.mean(frame.face_image[[61, 291, 0, 17], 1]))
        mouth_dy_img = sh_y - mouth_y
        lower_scale = (
            float(np.clip(0.165 / mouth_dy_img, 0.5 * x_scale, 1.8 * x_scale))
            if mouth_dy_img > 0.04
            else x_scale
        )
        if target_y_2d >= mouth_y:
            return (sh_y - target_y_2d) * lower_scale

        forehead_y = float(frame.face_image[10, 1])
        has_forehead = (
            float(np.max(np.abs(frame.face_image[10]))) > 1e-4 and (mouth_y - forehead_y) > 0.03
        )
        if has_forehead:
            upper_scale = float(
                np.clip(0.160 / (mouth_y - forehead_y), 0.40 * x_scale, 1.35 * x_scale)
            )
        else:
            upper_scale = min(lower_scale, 1.05 * x_scale)
        raw_dy = 0.165 + (mouth_y - target_y_2d) * upper_scale
        return _crown_cushion_dy(raw_dy, target_dx)

    if float(frame.pose_visibility[0]) >= 0.35:
        nose_y = float(frame.pose_image[0, 1])
        nose_dy_img = sh_y - nose_y
        lower_scale = (
            float(np.clip(0.22 / nose_dy_img, 0.5 * x_scale, 1.4 * x_scale))
            if nose_dy_img > 0.05
            else x_scale
        )
        if target_y_2d >= nose_y:
            return (sh_y - target_y_2d) * lower_scale
        upper_scale = min(lower_scale, 1.05 * x_scale)
        return _crown_cushion_dy(0.22 + (nose_y - target_y_2d) * upper_scale, target_dx)

    return _crown_cushion_dy((sh_y - target_y_2d) * x_scale, target_dx)


def _estimate_hand_depth_from_scale(
    frame: TrackingFrame,
    cal: CalibrationState,
    hand_image: np.ndarray,
    hand_world: np.ndarray,
    sh_l: np.ndarray,
    sh_r: np.ndarray,
) -> tuple[float, float, float] | None:
    """Estima profundidad Z (+hacia cámara) desde el tamaño aparente de la palma vs hombros."""
    aspect = max(0.5, float(frame.image_aspect))
    sh_w_flat = math.hypot(
        float(sh_l[0] - sh_r[0]),
        float(sh_l[1] - sh_r[1]) / aspect,
    )
    wrapped_yaw = ((frame.posture.body_yaw_deg - cal.yaw_offset_deg + 180.0) % 360.0) - 180.0
    yaw_cos = max(0.45, abs(math.cos(math.radians(wrapped_yaw))))
    body_px_per_m = sh_w_flat / (0.36 * yaw_cos)
    if body_px_per_m < 0.08:
        return None

    sum_img = 0.0
    sum_w2d = 0.0
    valid_pairs = 0
    for a, b in _PALM_DEPTH_PAIRS:
        if (
            float(np.max(np.abs(hand_image[a]))) <= 1e-4
            or float(np.max(np.abs(hand_image[b]))) <= 1e-4
        ):
            continue
        w_dx = float(hand_world[a, 0] - hand_world[b, 0])
        w_dy = float(hand_world[a, 1] - hand_world[b, 1])
        w_dz = float(hand_world[a, 2] - hand_world[b, 2])
        if w_dx * w_dx + w_dy * w_dy + w_dz * w_dz < 0.015 * 0.015:
            continue
        i_dx = float(hand_image[a, 0] - hand_image[b, 0])
        i_dy = float(hand_image[a, 1] - hand_image[b, 1]) / aspect
        sum_img += math.hypot(i_dx, i_dy)
        sum_w2d += math.hypot(w_dx, w_dy)
        valid_pairs += 1

    if valid_pairs < 3 or sum_w2d < 0.08 or sum_img < 0.02:
        return None

    hand_px_per_m = sum_img / sum_w2d
    r_scale = hand_px_per_m / body_px_per_m
    z_body_est = float(np.clip(0.85 / body_px_per_m, 0.45, 2.60))
    z_from_scale = z_body_est * (1.0 - 1.0 / max(0.35, r_scale))
    return float(z_from_scale), float(r_scale), z_body_est


def estimate_hands_together_weight(
    frame: TrackingFrame,
    min_limb_vis: float,
) -> float:
    """Devuelve peso [0..1] si ambas manos se juntan frente al cuerpo (aplauso o rezo)."""
    sh_l = frame.pose_image[LEFT_SHOULDER]
    sh_r = frame.pose_image[RIGHT_SHOULDER]
    sh_w_img = math.hypot(float(sh_l[0] - sh_r[0]), float(sh_l[1] - sh_r[1]))
    if sh_w_img < 0.08:
        return 0.0

    pose_vis = frame.pose_visibility

    # Al juntarse, las palmas (nudillo medio) quedan más cerca que las muñecas: se mide igual en
    # ambas.
    use_palms = (
        frame.left_hand_detected
        and frame.right_hand_detected
        and float(np.max(np.abs(frame.left_hand_image[9]))) > 1e-4
        and float(np.max(np.abs(frame.right_hand_image[9]))) > 1e-4
    )

    def _pt_2d(hand_det: bool, hand_img: np.ndarray, wrist_idx: int) -> np.ndarray | None:
        if hand_det:
            return hand_img[9 if use_palms else 0]
        if float(pose_vis[wrist_idx]) >= min_limb_vis:
            return frame.pose_image[wrist_idx]
        return None

    pt_l = _pt_2d(frame.left_hand_detected, frame.left_hand_image, LEFT_WRIST)
    pt_r = _pt_2d(frame.right_hand_detected, frame.right_hand_image, RIGHT_WRIST)
    if pt_l is None or pt_r is None:
        return 0.0

    # Evitar confundir manos ocultas tras la nuca cuando ambas muñecas Pose quedan cerca atrás.
    if not (frame.left_hand_detected or frame.right_hand_detected):
        sh_mid_2d = 0.5 * (sh_l + sh_r)
        wide_back = 0
        for el_idx, clav_sign in ((LEFT_ELBOW, 1.0), (RIGHT_ELBOW, -1.0)):
            if float(pose_vis[el_idx]) < min_limb_vis:
                continue
            el = frame.pose_image[el_idx]
            el_dx = float(el[0]) - float(sh_mid_2d[0])
            rel_el_y = (float(sh_mid_2d[1]) - float(el[1])) / sh_w_img
            if (el_dx * clav_sign > 0.0) and abs(el_dx) / sh_w_img >= 0.45 and rel_el_y >= -0.10:
                wide_back += 1
        if wide_back == 2:
            return 0.0

    aspect = max(0.5, float(frame.image_aspect))
    gap_norm = math.hypot(float(pt_l[0] - pt_r[0]), float(pt_l[1] - pt_r[1]) / aspect) / sh_w_img
    # Las manos van por delante de los hombros y la perspectiva agranda su separación (~x1.35):
    # unas palmas en contacto se miden a 0.15-0.24 anchos de hombros y sus muñecas a 0.22-0.32.
    full, none = (0.24, 0.40) if use_palms else (0.32, 0.48)
    weight = float(np.clip((none - gap_norm) / (none - full), 0.0, 1.0))
    # Brazos cruzados: las manos están cerca pero en lados opuestos; juntarlas los descruzaría.
    side = math.copysign(1.0, float(sh_l[0] - sh_r[0]))
    overlap = float(pt_l[0] - pt_r[0]) * side / sh_w_img
    return weight * float(np.clip((overlap + 0.18) / 0.12, 0.0, 1.0))


def estimate_wrist_target_3d(
    frame: TrackingFrame,
    cal: CalibrationState,
    world_gl: np.ndarray,
    chest_world: np.ndarray,
    chest_center: np.ndarray,
    clav_sign: float,
    hand_detected: bool,
    hand_image: np.ndarray,
    hand_world: np.ndarray,
    pose_elbow_idx: int,
    pose_wrist_idx: int,
    pose_vis: np.ndarray,
    min_limb_vis: float,
    depth_filter: OneEuroFilter | None = None,
    together_t: float = 0.0,
) -> tuple[np.ndarray, float, bool] | None:
    """Calcula (wrist_target_3d, blend, behind_head) para IK de brazos."""
    sh_l = frame.pose_image[LEFT_SHOULDER]
    sh_r = frame.pose_image[RIGHT_SHOULDER]
    sh_w_img = math.hypot(float(sh_l[0] - sh_r[0]), float(sh_l[1] - sh_r[1]))
    if sh_w_img < 0.05:
        return None

    sh_mid_2d = 0.5 * (sh_l + sh_r)
    has_palm = False
    scale_res: tuple[float, float, float] | None = None
    nape_elbow_only = False
    rel_el_y = -1.0
    el_dx_norm = 0.0
    el_raised_wide = False

    if float(pose_vis[pose_elbow_idx]) >= min_limb_vis:
        el_pt = frame.pose_image[pose_elbow_idx]
        el_offset_x = float(el_pt[0]) - float(sh_mid_2d[0])
        el_dx_norm = abs(el_offset_x) / sh_w_img
        rel_el_y = (float(sh_mid_2d[1]) - float(el_pt[1])) / sh_w_img
        el_raised_wide = (
            (el_offset_x * clav_sign > 0.0) and el_dx_norm >= 0.45 and rel_el_y >= -0.16
        )

    if hand_detected:
        has_palm = float(np.max(np.abs(hand_image[9]))) > 1e-4
        target_2d = hand_image[9] if has_palm else hand_image[0]
        rel_y_sh = (float(sh_mid_2d[1]) - float(target_2d[1])) / sh_w_img
        cross_sign = ((float(target_2d[0]) - float(sh_mid_2d[0])) / sh_w_img) * clav_sign
        blend = float(np.clip((rel_y_sh + 0.05) / 0.30, 0.0, 1.0))
        if rel_y_sh > -0.65:
            cross_blend = float(np.clip((0.12 - cross_sign) / 0.22, 0.0, 1.0))
            blend = max(blend, cross_blend)

        scale_res = _estimate_hand_depth_from_scale(frame, cal, hand_image, hand_world, sh_l, sh_r)
        if scale_res is not None and rel_y_sh > -0.45:
            z_scale = scale_res[0]
            depth_reach = float(np.clip((z_scale - 0.16) / 0.14, 0.0, 1.0))
            back_pull = float(np.clip((-0.06 - z_scale) / 0.10, 0.0, 0.65))
            blend = max(blend, depth_reach, back_pull)

        if frame.hand_over_face or frame.hand_over_mouth:
            blend = 1.0
    else:
        wrapped_yaw = ((frame.posture.body_yaw_deg - cal.yaw_offset_deg + 180.0) % 360.0) - 180.0
        if sh_w_img < 0.14 or abs(wrapped_yaw) >= 70.0:
            return None

        if float(pose_vis[pose_wrist_idx]) >= min_limb_vis:
            target_2d = frame.pose_image[pose_wrist_idx]
            rel_y_sh = (float(sh_mid_2d[1]) - float(target_2d[1])) / sh_w_img
            signed_dx_norm = ((float(target_2d[0]) - float(sh_mid_2d[0])) / sh_w_img) * clav_sign
            dx_norm = abs(signed_dx_norm)
            blend_y = float(np.clip((rel_y_sh - 0.10) / 0.25, 0.0, 1.0))
            cross_blend = (
                float(np.clip((-0.05 - signed_dx_norm) / 0.18, 0.0, 1.0))
                if rel_y_sh > -0.55
                else 0.0
            )
            blend_x = float(np.clip((0.85 - dx_norm) / 0.25, 0.0, 1.0))
            blend = max(blend_y, cross_blend) * blend_x
        elif el_raised_wide and el_dx_norm >= 0.48 and rel_el_y >= -0.14:
            nape_elbow_only = True
            target_2d = sh_mid_2d
            blend = float(np.clip((el_dx_norm - 0.48) / 0.16, 0.0, 1.0)) * float(
                np.clip((rel_el_y + 0.14) / 0.14, 0.0, 1.0)
            )
        else:
            return None

    if together_t > 0.01:
        blend = max(blend, together_t)

    if blend <= 0.01:
        return None

    x_scale = 0.36 / sh_w_img
    if nape_elbow_only:
        target_dx = clav_sign * float(np.clip(0.115 - 0.025 * max(0.0, rel_el_y), 0.08, 0.12))
        target_dy = float(np.clip(0.18 + 0.16 * rel_el_y, 0.13, 0.27))
    else:
        raw_dx = (float(target_2d[0]) - float(sh_mid_2d[0])) * x_scale
        raw_dy = _estimate_vertical_face_dy(frame, sh_mid_2d, float(target_2d[1]), raw_dx, x_scale)
        r_scale = scale_res[1] if scale_res is not None else 1.0
        if r_scale > 1.25 and not (frame.hand_over_face or frame.hand_over_mouth):
            parallax_div = 1.0 + 0.45 * (r_scale - 1.25)
            target_dx = raw_dx / parallax_div
            target_dy = raw_dy / (1.0 + 0.35 * (r_scale - 1.25))
        else:
            target_dx = raw_dx
            target_dy = raw_dy

    head_top_t = float(np.clip((target_dy - 0.27) / 0.07, 0.0, 1.0))
    pose_wr_ok = float(pose_vis[pose_wrist_idx]) >= 0.30
    if pose_wr_ok:
        sh_mid_gl = 0.5 * (world_gl[LEFT_SHOULDER] + world_gl[RIGHT_SHOULDER])
        z_from_pose = float(np.clip(world_gl[pose_wrist_idx, 2] - sh_mid_gl[2], -0.18, 0.50))
    else:
        z_from_pose = 0.16 * (1.0 - 0.55 * head_top_t)

    if scale_res is not None:
        z_scale, _, z_body_est = scale_res
        z_scale_clamped = float(np.clip(z_scale, -0.18, 0.50))
        if pose_wr_ok:
            base_w = float(np.clip(1.35 / max(0.6, z_body_est), 0.38, 0.85))
            close_boost = float(np.clip((abs(z_scale) - 0.22) / 0.14, 0.0, 1.0))
            w_scale = max(base_w, 0.85 + 0.10 * close_boost)
            z_est = w_scale * z_scale_clamped + (1.0 - w_scale) * z_from_pose
        else:
            z_est = z_scale_clamped
    else:
        z_est = z_from_pose

    nape_weight = 0.0
    if nape_elbow_only:
        nape_weight = 1.0
    elif (
        not hand_detected
        and 0.13 <= target_dy <= 0.34
        and (target_dx * clav_sign) >= -0.045
        and (el_raised_wide or z_from_pose < 0.06)
    ):
        # Mano tras la nuca: peso máximo cerca de la cabeza, que se apaga en los bordes.
        wx = float(np.clip(1.0 - max(0.0, abs(target_dx) - 0.11) / 0.13, 0.0, 1.0))
        wy_low = float(np.clip((target_dy - 0.13) / 0.05, 0.0, 1.0))
        wy_high = float(np.clip((0.35 - target_dy) / 0.05, 0.0, 1.0))
        nape_weight = wx * wy_low * wy_high

    nape_weight *= 1.0 - together_t

    if nape_weight > 0.01:
        min_side_x = clav_sign * 0.095
        # La mano en la nuca no debe cruzar al otro lado de la cabeza.
        crosses_midline = (clav_sign > 0.0 and target_dx < min_side_x) or (
            clav_sign < 0.0 and target_dx > min_side_x
        )
        if crosses_midline:
            target_dx = (1.0 - nape_weight) * target_dx + nape_weight * min_side_x

    torso_overlap = float(np.clip(1.0 - max(0.0, abs(target_dx) - 0.11) / 0.08, 0.0, 1.0))
    if frame.hand_over_face or frame.hand_over_mouth:
        torso_overlap = 1.0
    center_proximity = float(np.clip(1.0 - abs(target_dx) / 0.24, 0.0, 1.0))
    chest_top_t = float(np.clip((target_dy - 0.02) / 0.10, 0.0, 1.0))
    front_clear_z = (
        torso_overlap
        * (0.118 + 0.027 * chest_top_t + 0.020 * center_proximity)
        * (1.0 - 0.72 * head_top_t)
    )
    joint_front_z = together_t * (0.195 - 0.075 * head_top_t)
    front_clear_z = max(front_clear_z, joint_front_z)
    target_dz_front = (
        max(z_est, front_clear_z)
        if (target_dy > -0.45 or frame.hand_over_face or together_t > 0.01)
        else z_est
    )
    target_dz = (1.0 - nape_weight) * target_dz_front + nape_weight * (-0.135)
    target_dz = float(np.clip(target_dz, -0.18, 0.50))
    if depth_filter is not None:
        target_dz = float(np.clip(depth_filter(target_dz, frame.timestamp_s), -0.18, 0.50))

    sh_mid_3d = chest_center + quat_rotate_vec(
        chest_world, np.array([0.0, 0.08, 0.0], dtype=np.float32)
    )
    target_world_3d = sh_mid_3d + quat_rotate_vec(
        chest_world, np.array([target_dx, target_dy, target_dz], dtype=np.float32)
    )

    if hand_detected and has_palm:
        palm_fwd_gl = normalize(mp_world_to_gl(hand_world[9] - hand_world[0]))
        if float(np.linalg.norm(palm_fwd_gl)) < 1e-4:
            palm_fwd_gl = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        target_world_3d = target_world_3d - palm_fwd_gl * 0.075

    return target_world_3d, blend, nape_weight > 0.5
