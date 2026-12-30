"""Conversor de TrackingFrame (MediaPipe 3D + cadera + manos + cara) a pose humanoide."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from curituber.core.filters import OneEuroFilter
from curituber.core.math3d import (
    normalize,
    quat_conj,
    quat_from_axis_angle,
    quat_from_euler_xyz_deg,
    quat_from_two_vectors,
    quat_identity,
    quat_mul,
    quat_normalize,
    quat_rotate_vec,
    quat_slerp,
)
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.core.types import AvatarPose, CalibrationState, TrackingFrame
from curituber.retarget.face_expression import face_expression
from curituber.retarget.ik import (
    estimate_finger_poses,
    hand_target_rotation,
    mp_world_to_gl,
    push_out_of_sphere,
    shoulder_pivot_world,
    solve_aim_local,
    solve_limb_chain,
    solve_two_bone_ik,
    split_axial_twist,
)
from curituber.retarget.skeleton import CANONICAL_BONES, DEFAULT_REST_DIRS
from curituber.retarget.smoothing import PoseTransitionConfig, PoseTransitionSmoother
from curituber.retarget.wrist_target import estimate_hands_together_weight, estimate_wrist_target_3d


@dataclass(frozen=True)
class RetargetConfig:
    """Parámetros de retargeting 3D (escala de balanceo, límites y anticolisión)."""

    hip_sway_scale: float = 0.35
    hip_bounce_scale: float = 0.14
    max_hip_roll_deg: float = 22.0
    max_torso_twist_deg: float = 48.0
    min_limb_visibility: float = 0.32
    relaxed_arm_drop_deg: float = 62.0
    limb_hold_s: float = 0.35
    limb_decay_s: float = 1.10
    head_keepout_radius: float = 0.125
    chest_keepout_radius: float = 0.145
    use_hand_wrist_ik: bool = True
    hand_wrist_rot_weight: float = 1.0
    transition: PoseTransitionConfig = field(default_factory=PoseTransitionConfig)


@dataclass
class _ArmMemory:
    """Memoria temporal por brazo para evitar teletransportes al tapar codo/muñeca."""

    upper_dir: np.ndarray | None = None
    upper_ts: float = -1e9
    lower_dir: np.ndarray | None = None
    lower_ts: float = -1e9
    behind_head: bool = False
    depth_filter: OneEuroFilter = field(
        default_factory=lambda: OneEuroFilter(min_cutoff=2.2, beta=0.14)
    )

    def reset(self) -> None:
        self.upper_dir = None
        self.upper_ts = -1e9
        self.lower_dir = None
        self.lower_ts = -1e9
        self.behind_head = False
        self.depth_filter.reset()


class HumanoidRetargeter:
    """Convierte landmarks 3D, cadera, manos y cara en pose local de esqueleto."""

    def __init__(
        self,
        config: RetargetConfig | None = None,
        rest_dirs: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.config = config or RetargetConfig()
        self._rest_dirs = rest_dirs or DEFAULT_REST_DIRS
        self._axis_y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self._axis_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._axis_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        drop_rad = math.radians(self.config.relaxed_arm_drop_deg)
        self._idle_left_arm = quat_from_axis_angle(self._axis_z, -drop_rad)
        self._idle_right_arm = quat_from_axis_angle(self._axis_z, drop_rad)
        self._neutral_hip_y: float | None = None
        self._arm_mem: dict[str, _ArmMemory] = {
            "left": _ArmMemory(),
            "right": _ArmMemory(),
        }
        self._smoother = PoseTransitionSmoother(self.config.transition)

    def reset(self) -> None:
        self._neutral_hip_y = None
        self._arm_mem["left"].reset()
        self._arm_mem["right"].reset()
        self._smoother.reset()

    def set_rest_dirs(self, rest_dirs: dict[str, np.ndarray] | None) -> None:
        """Actualiza direcciones de reposo (p. ej. dedos) al cambiar de avatar en vivo."""
        self._rest_dirs = rest_dirs or DEFAULT_REST_DIRS

    def _dir_if_visible(
        self,
        world_gl: np.ndarray,
        vis: np.ndarray,
        a: int,
        b: int,
    ) -> np.ndarray | None:
        th = self.config.min_limb_visibility
        if float(vis[a]) < th or float(vis[b]) < th:
            return None
        d = normalize(world_gl[b] - world_gl[a])
        return d if float(np.linalg.norm(d)) > 1e-4 else None

    def _hold_or_decay_dir(
        self,
        live_dir: np.ndarray | None,
        cached_dir: np.ndarray | None,
        cached_ts: float,
        fallback_dir: np.ndarray,
        timestamp_s: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        if live_dir is not None:
            return live_dir, live_dir.copy(), float(timestamp_s)
        if cached_dir is None:
            return None, None, cached_ts

        elapsed = float(timestamp_s) - cached_ts
        if elapsed <= self.config.limb_hold_s:
            return cached_dir, cached_dir, cached_ts
        if elapsed <= self.config.limb_decay_s:
            t = (elapsed - self.config.limb_hold_s) / max(
                1e-4, self.config.limb_decay_s - self.config.limb_hold_s
            )
            blended = normalize((1.0 - t) * cached_dir + t * fallback_dir)
            if float(np.linalg.norm(blended)) > 1e-4:
                return blended, cached_dir, cached_ts
        return None, None, cached_ts

    def _apply_arm_keepout(
        self,
        clav_world: np.ndarray,
        chest_world: np.ndarray,
        chest_center: np.ndarray,
        side: str,
        u_dir: np.ndarray | None,
        l_dir: np.ndarray | None,
        prefer_back: bool = False,
    ) -> np.ndarray | None:
        """Evita que la muñeca/mano atraviese la cabeza o el pecho (delante o en la nuca)."""
        if u_dir is None or l_dir is None:
            return l_dir

        sign = 1.0 if side == "left" else -1.0
        head_center = chest_center + quat_rotate_vec(
            chest_world, np.array([0.0, 0.31, 0.0], dtype=np.float32)
        )
        shoulder_pos = shoulder_pivot_world(chest_center, chest_world, clav_world, sign)
        front_dir = quat_rotate_vec(chest_world, self._axis_z)

        elbow_pos = shoulder_pos + u_dir * 0.26
        wrist_pos = elbow_pos + l_dir * 0.24
        forearm_len = 0.24
        for _ in range(4):
            wrist_safe = push_out_of_sphere(
                wrist_pos,
                head_center,
                self.config.head_keepout_radius,
                front_dir,
                prefer_back=prefer_back,
            )
            wrist_safe = push_out_of_sphere(
                wrist_safe,
                chest_center,
                self.config.chest_keepout_radius,
                front_dir,
                prefer_back=prefer_back,
            )
            if not prefer_back:
                mid_pos = 0.5 * (elbow_pos + wrist_safe)
                mid_safe = push_out_of_sphere(
                    mid_pos,
                    chest_center,
                    self.config.chest_keepout_radius * 0.90,
                    front_dir,
                    prefer_back=False,
                )
                wrist_safe = wrist_safe + (mid_safe - mid_pos)
            dir_step = normalize(wrist_safe - elbow_pos)
            if float(np.linalg.norm(dir_step)) < 1e-4:
                return l_dir
            wrist_pos = elbow_pos + dir_step * forearm_len

        adjusted = normalize(wrist_pos - elbow_pos)
        return adjusted if float(np.linalg.norm(adjusted)) > 1e-4 else l_dir

    def _solve_torso_and_head(
        self,
        frame: TrackingFrame,
        world_gl: np.ndarray,
        cal: CalibrationState,
        rotations: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calcula root_translation, chest_world_rot y hips_world_rot."""
        yaw_deg = frame.posture.body_yaw_deg - cal.yaw_offset_deg
        hip_yaw_deg = frame.posture.hip_yaw_deg - cal.yaw_offset_deg
        twist_deg = float(
            np.clip(
                frame.posture.torso_twist_deg,
                -self.config.max_torso_twist_deg,
                self.config.max_torso_twist_deg,
            )
        )
        base_yaw_deg = hip_yaw_deg if frame.posture.hips_visible else yaw_deg
        hip_roll_deg = float(
            np.clip(
                frame.posture.hip_roll_deg,
                -self.config.max_hip_roll_deg,
                self.config.max_hip_roll_deg,
            )
        )

        hip_mid = 0.5 * (world_gl[LEFT_HIP] + world_gl[RIGHT_HIP])
        sh_mid = 0.5 * (world_gl[LEFT_SHOULDER] + world_gl[RIGHT_SHOULDER])
        spine_dir = normalize(sh_mid - hip_mid)
        if float(np.linalg.norm(spine_dir)) < 1e-4:
            spine_dir = self._axis_y

        q_hips_yaw = quat_from_axis_angle(self._axis_y, -math.radians(base_yaw_deg))
        q_hips_roll = quat_from_axis_angle(self._axis_z, math.radians(hip_roll_deg))
        q_hips_world = quat_normalize(quat_mul(q_hips_yaw, q_hips_roll))
        rotations["hips"] = q_hips_world

        q_lean_full = quat_from_two_vectors(
            quat_rotate_vec(q_hips_world, self._axis_y),
            spine_dir,
        )
        q_spine_lean = quat_slerp(quat_identity(), q_lean_full, 0.45)
        q_chest_lean = quat_slerp(quat_identity(), q_lean_full, 0.55)

        q_spine_twist = quat_from_axis_angle(self._axis_y, -math.radians(twist_deg * 0.4))
        q_chest_twist = quat_from_axis_angle(self._axis_y, -math.radians(twist_deg * 0.6))
        breath_pitch = quat_from_axis_angle(
            self._axis_x, math.radians(0.8 * math.sin(frame.timestamp_s * 1.9))
        )

        spine_world = quat_normalize(quat_mul(q_spine_lean, quat_mul(q_hips_world, q_spine_twist)))
        chest_world = quat_normalize(
            quat_mul(q_chest_lean, quat_mul(spine_world, quat_mul(q_chest_twist, breath_pitch)))
        )
        rotations["spine"] = quat_normalize(quat_mul(quat_conj(q_hips_world), spine_world))
        rotations["chest"] = quat_normalize(quat_mul(quat_conj(spine_world), chest_world))

        face_weight = (
            1.0 if frame.face_detected else float(np.clip(frame.face_pose_confidence, 0.0, 1.0))
        )
        # Cuando el cuerpo gira más de 75° hacia perfil/espalda, soltar la orientación facial
        # mundial para que la cabeza gire con el torso en vez de torcer el cuello hacia cámara.
        yaw_guard = float(np.clip((105.0 - abs(base_yaw_deg)) / 30.0, 0.0, 1.0))
        face_weight *= yaw_guard
        q_pose_head_rel = quat_identity()
        nose_dir = normalize(world_gl[0] - sh_mid)
        if float(np.linalg.norm(nose_dir)) > 1e-4:
            head_target = normalize(
                np.array([nose_dir[0], 0.9, nose_dir[2] * 0.4], dtype=np.float32)
            )
            q_pose_head_rel, _ = solve_aim_local(chest_world, self._axis_y, head_target)

        if face_weight > 0.01:
            head_off = cal.head_offset_deg if cal.head_offset_deg is not None else np.zeros(3)
            euler = frame.head_euler_deg - head_off
            q_head_world = quat_from_euler_xyz_deg(
                float(np.clip(euler[0], -45.0, 45.0)),
                float(np.clip(euler[1], -75.0, 75.0)),
                float(np.clip(euler[2], -40.0, 40.0)),
            )
            q_face_rel = quat_normalize(quat_mul(quat_conj(chest_world), q_head_world))
            q_head_rel = quat_slerp(q_pose_head_rel, q_face_rel, face_weight)
        else:
            q_head_rel = q_pose_head_rel

        # Concentrar el giro/ladeo en la base del cráneo (80%) para no retorcer la base del cuello.
        rotations["neck"] = quat_slerp(quat_identity(), q_head_rel, 0.20)
        rotations["head"] = quat_slerp(quat_identity(), q_head_rel, 0.80)

        hip_dx = frame.posture.hip_center_xy[0] - cal.hip_offset_x
        sway_x = (
            hip_dx * self.config.hip_sway_scale + frame.posture.hip_sway * 0.12
            if frame.posture.hips_visible
            else frame.posture.hip_sway * 0.05
        )
        sway_x = float(np.clip(sway_x, -0.45, 0.45))

        bounce_y = 0.008 * math.sin(frame.timestamp_s * 2.2)
        if frame.posture.lower_body_blend > 0.2:
            cur_hip_y = frame.posture.hip_center_xy[1]
            if self._neutral_hip_y is None:
                self._neutral_hip_y = cur_hip_y
            dy = (self._neutral_hip_y - cur_hip_y) * self.config.hip_bounce_scale
            bounce_y += float(np.clip(dy * frame.posture.lower_body_blend, -0.18, 0.18))
        else:
            self._neutral_hip_y = None

        root_trans = np.array([sway_x, bounce_y, 0.0], dtype=np.float32)
        return root_trans, chest_world, q_hips_world

    def _solve_arm(
        self,
        frame: TrackingFrame,
        cal: CalibrationState,
        world_gl: np.ndarray,
        chest_world: np.ndarray,
        chest_center: np.ndarray,
        rotations: dict[str, np.ndarray],
        *,
        side: str,
        sh_i: int,
        el_i: int,
        wr_i: int,
        sh_elev_deg: float,
        idle_arm: np.ndarray,
        hand_det: bool,
        hand_w: np.ndarray,
        openness: float,
        ik_res: tuple[np.ndarray, float, bool] | None,
        together_t: float = 0.0,
    ) -> None:
        vis = frame.pose_visibility
        clav_k, upper_k, lower_k = f"{side}Shoulder", f"{side}UpperArm", f"{side}LowerArm"
        hand_k = f"{side}Hand"

        clav_sign = 1.0 if side == "left" else -1.0
        clav_rot = quat_from_axis_angle(self._axis_z, clav_sign * math.radians(float(sh_elev_deg)))
        rotations[clav_k] = clav_rot
        clav_world = quat_normalize(quat_mul(chest_world, clav_rot))

        mem = self._arm_mem[side]
        raw_u_dir = self._dir_if_visible(world_gl, vis, sh_i, el_i)
        raw_l_dir = self._dir_if_visible(world_gl, vis, el_i, wr_i)

        if ik_res is None:
            mem.depth_filter.reset()
            mem.behind_head = False
        else:
            wrist_target_3d, ik_blend, behind_head = ik_res
            mem.behind_head = behind_head
            shoulder_pos = shoulder_pivot_world(chest_center, chest_world, clav_world, clav_sign)
            default_hint = (
                np.array([clav_sign * 0.85, 0.35, -0.20], dtype=np.float32)
                if behind_head
                else np.array([clav_sign * 0.35, -0.82, 0.45], dtype=np.float32)
            )
            elbow_hint = raw_u_dir if raw_u_dir is not None else normalize(default_hint)
            if not behind_head and raw_u_dir is not None:
                # Si la mano cruza al frente y Pose invierte el codo hacia atrás/adentro, acotarlo.
                local_hint = quat_rotate_vec(quat_conj(chest_world), elbow_hint)
                local_w = quat_rotate_vec(quat_conj(chest_world), wrist_target_3d - chest_center)
                if float(local_w[2]) > 0.04:
                    local_hint[2] = max(float(local_hint[2]), -0.05)
                    if float(local_hint[0]) * clav_sign < -0.15:
                        local_hint[0] = -0.15 * clav_sign
                    h_norm = normalize(local_hint)
                    if float(np.linalg.norm(h_norm)) > 1e-4:
                        elbow_hint = quat_rotate_vec(chest_world, h_norm)
            if not behind_head and together_t > 0.01:
                prayer_hint = quat_rotate_vec(
                    chest_world,
                    normalize(np.array([clav_sign * 0.55, -0.78, 0.32], dtype=np.float32)),
                )
                hint_w = 0.55 * together_t
                elbow_hint = normalize((1.0 - hint_w) * elbow_hint + hint_w * prayer_hint)
            ik_u, ik_l = solve_two_bone_ik(shoulder_pos, wrist_target_3d, elbow_hint)
            raw_u_dir = (
                normalize((1.0 - ik_blend) * raw_u_dir + ik_blend * ik_u)
                if (raw_u_dir is not None and ik_blend < 0.99)
                else ik_u
            )
            raw_l_dir = (
                normalize((1.0 - ik_blend) * raw_l_dir + ik_blend * ik_l)
                if (raw_l_dir is not None and ik_blend < 0.99)
                else ik_l
            )

        idle_upper_dir = quat_rotate_vec(quat_mul(clav_world, idle_arm), self._rest_dirs[upper_k])
        u_dir, mem.upper_dir, mem.upper_ts = self._hold_or_decay_dir(
            raw_u_dir, mem.upper_dir, mem.upper_ts, idle_upper_dir, frame.timestamp_s
        )
        fallback_lower_dir = u_dir if u_dir is not None else idle_upper_dir
        l_dir, mem.lower_dir, mem.lower_ts = self._hold_or_decay_dir(
            raw_l_dir, mem.lower_dir, mem.lower_ts, fallback_lower_dir, frame.timestamp_s
        )
        prefer_back = mem.behind_head
        if not prefer_back and not self.config.use_hand_wrist_ik and u_dir is not None and l_dir is not None:
            front_dir = quat_rotate_vec(chest_world, self._axis_z)
            if float(np.dot(u_dir * 0.26 + l_dir * 0.24, front_dir)) < -0.05:
                prefer_back = True
        l_dir = self._apply_arm_keepout(
            clav_world, chest_world, chest_center, side, u_dir, l_dir, prefer_back=prefer_back
        )

        u_rot, l_rot, lower_world = solve_limb_chain(
            clav_world,
            self._rest_dirs[upper_k],
            self._rest_dirs[lower_k],
            u_dir,
            l_dir,
            idle_arm,
            quat_identity(),
        )
        rotations[upper_k] = u_rot
        rotations[lower_k] = l_rot

        if hand_det:
            rot_w = float(np.clip(self.config.hand_wrist_rot_weight, 0.0, 1.0))
            if rot_w > 0.01:
                raw_hand = hand_target_rotation(
                    hand_w, lower_world, self._rest_dirs[hand_k], is_left=(side == "left")
                )
                if rot_w < 0.999:
                    raw_hand = quat_slerp(quat_identity(), raw_hand, rot_w)
                fa_twist, hand_rem = split_axial_twist(
                    raw_hand, self._rest_dirs[lower_k], fraction=0.50
                )
                rotations[lower_k] = quat_normalize(quat_mul(l_rot, fa_twist))
                rotations[hand_k] = hand_rem
            self._solve_fingers(side, hand_w, openness, together_t, rotations)

    def _finger_rest_xz(self, side: str, fname: str) -> np.ndarray:
        """Dirección unitaria XZ de reposo del dedo (desde el .glb o estándar si no viene)."""
        sign_x = 1.0 if side == "left" else -1.0
        raw = self._rest_dirs.get(f"{side}{fname}")
        if raw is not None:
            v = normalize(np.array([float(raw[0]), 0.0, float(raw[2])], dtype=np.float32))
            if float(np.linalg.norm(v)) > 1e-4:
                return v
        if fname == "Thumb":
            return normalize(np.array([sign_x * 0.72, 0.0, 0.69], dtype=np.float32))
        return np.array([sign_x, 0.0, 0.0], dtype=np.float32)

    def _solve_fingers(
        self,
        side: str,
        hand_w: np.ndarray,
        openness: float,
        together_t: float,
        rotations: dict[str, np.ndarray],
    ) -> None:
        """Resuelve puño, convergencia de dedos y oposición del pulgar sobre su eje real."""
        sign_x = 1.0 if side == "left" else -1.0
        sign = -sign_x  # -1 izq, +1 der
        curl_deg = (1.0 - float(openness)) * 70.0
        rotations[f"{side}Fingers"] = quat_from_axis_angle(
            self._axis_z, sign * math.radians(curl_deg)
        )
        f_poses = estimate_finger_poses(hand_w)
        relax = 1.0 - together_t if together_t > 0.01 and openness >= 0.40 else 1.0

        for fname in ("Index", "Middle", "Ring", "Pinky"):
            prox, dist, splay_deg = f_poses[fname]
            v_xz = self._finger_rest_xz(side, fname)
            flex_axis = normalize(np.cross(self._axis_y, v_xz))
            fan_rad = float(
                np.clip(math.atan2(float(v_xz[2]), max(1e-4, sign_x * float(v_xz[0]))), -0.60, 0.60)
            )
            converge = min(1.0, prox * 1.15) * relax
            yaw_rad = sign * (math.radians(splay_deg * relax) - fan_rad * converge)
            q_flex = quat_from_axis_angle(flex_axis, math.radians(prox * relax * 94.0))
            q_yaw = quat_from_axis_angle(self._axis_y, yaw_rad)
            rotations[f"{side}{fname}"] = quat_normalize(quat_mul(q_yaw, q_flex))
            rotations[f"{side}{fname}Tip"] = quat_from_axis_angle(
                flex_axis, math.radians(dist * relax * 114.0)
            )

        t_prox, t_dist, t_splay = f_poses["Thumb"]
        t_xz = self._finger_rest_xz(side, "Thumb")
        flex_axis_t = normalize(np.cross(self._axis_y, t_xz))
        sign_opp = sign_x  # +1 izq, -1 der: gira el pulgar desde +Z hacia los dedos cerrados
        q_drop = quat_from_axis_angle(flex_axis_t, math.radians(t_prox * relax * 38.0))
        q_yaw_t = quat_from_axis_angle(
            self._axis_y, sign_opp * math.radians(t_prox * relax * 42.0 - t_splay * relax)
        )
        rotations[f"{side}Thumb"] = quat_normalize(quat_mul(q_yaw_t, q_drop))
        tip_axis = normalize(0.50 * flex_axis_t + 0.86 * (sign_opp * self._axis_y))
        rotations[f"{side}ThumbTip"] = quat_from_axis_angle(
            tip_axis, math.radians(t_dist * relax * 64.0)
        )

    def solve(
        self,
        frame: TrackingFrame,
        calibration: CalibrationState | None = None,
    ) -> AvatarPose:
        """Convierte un TrackingFrame en rotaciones locales de huesos para animar el avatar."""
        cal = calibration or CalibrationState()
        rotations: dict[str, np.ndarray] = {name: quat_identity() for name in CANONICAL_BONES}

        bs = frame.face_blendshapes
        blink_l = float(bs.get("eyeBlinkLeft", 0.0))
        blink_r = float(bs.get("eyeBlinkRight", 0.0))
        head_rel = frame.head_euler_deg - (
            cal.head_offset_deg if cal.head_offset_deg is not None else 0.0
        )
        expr = face_expression(
            bs,
            frame.mouth_open_effective,
            cal.face_neutral,
            head_yaw_deg=float(head_rel[1]),
            head_roll_deg=float(head_rel[2]),
        )
        smile = expr.smile

        if not frame.pose_detected:
            self._arm_mem["left"].reset()
            self._arm_mem["right"].reset()
            rotations["leftUpperArm"] = self._idle_left_arm
            rotations["rightUpperArm"] = self._idle_right_arm
            breath_y = 0.008 * math.sin(frame.timestamp_s * 2.0)
            raw_pose = AvatarPose(
                root_translation=np.array([0.0, breath_y, 0.0], dtype=np.float32),
                local_rotations=rotations,
                mouth_open=expr.mouth_open,
                smile=smile,
                blink_left=blink_l,
                blink_right=blink_r,
                gaze_xy=frame.gaze_xy,
                left_hand_openness=0.0,
                right_hand_openness=0.0,
                lower_body_blend=0.0,
                mouth_shape=expr.shape,
            )
            return self._smoother.update(raw_pose, frame.timestamp_s)

        world_gl = np.array([mp_world_to_gl(p) for p in frame.pose_world], dtype=np.float32)
        vis = frame.pose_visibility

        if abs(cal.yaw_offset_deg) > 1e-3:
            q_cal = quat_from_axis_angle(self._axis_y, math.radians(cal.yaw_offset_deg))
            world_gl = np.array([quat_rotate_vec(q_cal, p) for p in world_gl], dtype=np.float32)

        root_trans, chest_world, hips_world = self._solve_torso_and_head(
            frame, world_gl, cal, rotations
        )

        hips_center = np.array([0.0, 0.92, 0.0], dtype=np.float32) + root_trans
        chest_center = hips_center + quat_rotate_vec(
            hips_world, np.array([0.0, 0.36, 0.0], dtype=np.float32)
        )

        together_t = estimate_hands_together_weight(frame, self.config.min_limb_visibility)
        arm_specs = (
            (
                "left",
                1.0,
                LEFT_SHOULDER,
                LEFT_ELBOW,
                LEFT_WRIST,
                frame.posture.left_shoulder_elev_deg,
                self._idle_left_arm,
                frame.left_hand_detected,
                frame.left_hand_world,
                frame.left_hand_image,
                frame.left_hand_openness,
            ),
            (
                "right",
                -1.0,
                RIGHT_SHOULDER,
                RIGHT_ELBOW,
                RIGHT_WRIST,
                frame.posture.right_shoulder_elev_deg,
                self._idle_right_arm,
                frame.right_hand_detected,
                frame.right_hand_world,
                frame.right_hand_image,
                frame.right_hand_openness,
            ),
        )
        ik_targets: dict[str, tuple[np.ndarray, float, bool] | None] = {
            "left": None,
            "right": None,
        }
        if self.config.use_hand_wrist_ik:
            for side, sign, _, el_i, wr_i, _, _, hand_det, hand_w, hand_img, _ in arm_specs:
                ik_targets[side] = estimate_wrist_target_3d(
                    frame,
                    cal,
                    world_gl,
                    chest_world,
                    chest_center,
                    sign,
                    hand_det,
                    hand_img,
                    hand_w,
                    el_i,
                    wr_i,
                    vis,
                    self.config.min_limb_visibility,
                    depth_filter=self._arm_mem[side].depth_filter,
                    together_t=together_t,
                )

        ik_l, ik_r = ik_targets["left"], ik_targets["right"]
        if together_t > 0.01 and ik_l is not None and ik_r is not None and not (ik_l[2] or ik_r[2]):
            # Unificar profundidad y centro lateral dejando una separación de palmas (~5 cm) para no
            # atravesarse.
            w_l = 1.0 if frame.left_hand_detected else 0.40
            w_r = 1.0 if frame.right_hand_detected else 0.40
            shared_mid = (w_l * ik_l[0] + w_r * ik_r[0]) / (w_l + w_r)
            chest_right = quat_rotate_vec(chest_world, self._axis_x)
            for side, sign, raw_ik in (("left", 1.0, ik_l), ("right", -1.0, ik_r)):
                sym_pt = shared_mid + chest_right * (sign * 0.025)
                blended_pt = (1.0 - together_t) * raw_ik[0] + together_t * sym_pt
                ik_targets[side] = (blended_pt, max(raw_ik[1], together_t), False)

        left_open = frame.left_hand_openness
        right_open = frame.right_hand_openness
        if together_t > 0.01 and max(left_open, right_open) >= 0.40:
            peak_open = max(left_open, right_open)
            left_open = max(left_open, peak_open * together_t)
            right_open = max(right_open, peak_open * together_t)

        for side, _, sh_i, el_i, wr_i, sh_elev_deg, idle_arm, hand_det, hand_w, _, _ in arm_specs:
            openness = left_open if side == "left" else right_open
            self._solve_arm(
                frame,
                cal,
                world_gl,
                chest_world,
                chest_center,
                rotations,
                side=side,
                sh_i=sh_i,
                el_i=el_i,
                wr_i=wr_i,
                sh_elev_deg=sh_elev_deg,
                idle_arm=idle_arm,
                hand_det=hand_det,
                hand_w=hand_w,
                openness=openness,
                ik_res=ik_targets[side],
                together_t=together_t,
            )

        leg_blend = float(np.clip(frame.posture.lower_body_blend, 0.0, 1.0))
        if leg_blend > 0.01:
            for side, hip_i, knee_i, ankle_i in (
                ("left", LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
                ("right", RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
            ):
                u_k, l_k = f"{side}UpperLeg", f"{side}LowerLeg"
                u_dir = self._dir_if_visible(world_gl, vis, hip_i, knee_i)
                l_dir = self._dir_if_visible(world_gl, vis, knee_i, ankle_i)
                u_rot, l_rot, _ = solve_limb_chain(
                    hips_world,
                    self._rest_dirs[u_k],
                    self._rest_dirs[l_k],
                    u_dir,
                    l_dir,
                    quat_identity(),
                    quat_identity(),
                )
                rotations[u_k] = quat_slerp(quat_identity(), u_rot, leg_blend)
                rotations[l_k] = quat_slerp(quat_identity(), l_rot, leg_blend)

        mouth = expr.mouth_open
        gx, gy = frame.gaze_xy

        rotations["jaw"] = quat_from_axis_angle(self._axis_x, math.radians(mouth * 26.0))
        rotations["eyeL"] = quat_from_euler_xyz_deg(-gy * 10.0, gx * 14.0, 0.0)
        rotations["eyeR"] = quat_from_euler_xyz_deg(-gy * 10.0, gx * 14.0, 0.0)

        raw_pose = AvatarPose(
            root_translation=root_trans,
            local_rotations=rotations,
            mouth_open=mouth,
            smile=smile,
            blink_left=blink_l,
            blink_right=blink_r,
            gaze_xy=frame.gaze_xy,
            left_hand_openness=frame.left_hand_openness,
            right_hand_openness=frame.right_hand_openness,
            lower_body_blend=leg_blend,
            mouth_shape=expr.shape,
        )
        return self._smoother.update(raw_pose, frame.timestamp_s)
