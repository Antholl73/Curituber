"""Suavizado adaptativo de transiciones 3D para evitar saltos bruscos en el avatar."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from curituber.core.math3d import quat_identity, quat_normalize, quat_slerp
from curituber.core.types import AvatarPose, MouthShape
from curituber.retarget.skeleton import CANONICAL_BONES, FINGER_NAMES


@dataclass(frozen=True)
class BoneSmoothProfile:
    """Respuesta exponencial y límite de velocidad angular por grupo de huesos."""

    tau: float
    tau_jump: float
    jump_speed_rad_s: float
    max_speed_rad_s: float


_ARM_PROFILE = BoneSmoothProfile(
    tau=0.030, tau_jump=0.065, jump_speed_rad_s=11.0, max_speed_rad_s=14.0
)
_HAND_PROFILE = BoneSmoothProfile(
    tau=0.040, tau_jump=0.070, jump_speed_rad_s=12.0, max_speed_rad_s=15.0
)
_FINGER_PROFILE = BoneSmoothProfile(
    tau=0.018, tau_jump=0.038, jump_speed_rad_s=18.0, max_speed_rad_s=24.0
)
_TORSO_PROFILE = BoneSmoothProfile(
    tau=0.045, tau_jump=0.080, jump_speed_rad_s=7.5, max_speed_rad_s=9.5
)
_HEAD_PROFILE = BoneSmoothProfile(
    tau=0.035, tau_jump=0.070, jump_speed_rad_s=9.0, max_speed_rad_s=11.5
)
_FACE_PROFILE = BoneSmoothProfile(
    tau=0.022, tau_jump=0.045, jump_speed_rad_s=14.0, max_speed_rad_s=18.0
)
_LEG_PROFILE = BoneSmoothProfile(
    tau=0.040, tau_jump=0.075, jump_speed_rad_s=9.5, max_speed_rad_s=12.0
)

_BONE_PROFILES: dict[str, BoneSmoothProfile] = {
    "hips": _TORSO_PROFILE,
    "spine": _TORSO_PROFILE,
    "chest": _TORSO_PROFILE,
    "neck": _HEAD_PROFILE,
    "head": _HEAD_PROFILE,
    "jaw": _FACE_PROFILE,
    "eyeL": _FACE_PROFILE,
    "eyeR": _FACE_PROFILE,
    "leftShoulder": _ARM_PROFILE,
    "rightShoulder": _ARM_PROFILE,
    "leftUpperArm": _ARM_PROFILE,
    "rightUpperArm": _ARM_PROFILE,
    "leftLowerArm": _ARM_PROFILE,
    "rightLowerArm": _ARM_PROFILE,
    "leftHand": _HAND_PROFILE,
    "rightHand": _HAND_PROFILE,
    "leftFingers": _HAND_PROFILE,
    "rightFingers": _HAND_PROFILE,
    **{
        f"{side}{fname}{suffix}": _FINGER_PROFILE
        for side in ("left", "right")
        for fname in FINGER_NAMES
        for suffix in ("", "Tip")
    },
    "leftUpperLeg": _LEG_PROFILE,
    "rightUpperLeg": _LEG_PROFILE,
    "leftLowerLeg": _LEG_PROFILE,
    "rightLowerLeg": _LEG_PROFILE,
}


@dataclass(frozen=True)
class PoseTransitionConfig:
    """Configuración de transición suave 3D sobre rotaciones, raíz y blendshapes."""

    enabled: bool = True
    max_dt_s: float = 0.12
    reset_gap_s: float = 1.0
    root_tau: float = 0.045
    root_max_speed_m_s: float = 1.8
    scalar_tau: float = 0.040
    fast_scalar_tau: float = 0.020


def _quat_angle(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


def _lerp_scalar(prev: float, target: float, alpha: float) -> float:
    return prev + (target - prev) * alpha


@dataclass
class _ScalarState:
    mouth_open: float = 0.0
    smile: float = 0.0
    blink_left: float = 0.0
    blink_right: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    left_hand_openness: float = 0.0
    right_hand_openness: float = 0.0
    lower_body_blend: float = 0.0
    smile_tilt: float = 0.0
    pucker: float = 0.0
    stretch: float = 0.0
    frown: float = 0.0
    mouth_side: float = 0.0


class PoseTransitionSmoother:
    """Suaviza rotaciones SLERP por hueso limitando saltos bruscos y manteniendo agilidad."""

    def __init__(self, config: PoseTransitionConfig | None = None) -> None:
        self.config = config or PoseTransitionConfig()
        self._initialized = False
        self._last_ts = 0.0
        self._rotations: dict[str, np.ndarray] = {name: quat_identity() for name in CANONICAL_BONES}
        self._targets: dict[str, np.ndarray] = {name: quat_identity() for name in CANONICAL_BONES}
        self._root = np.zeros((3,), dtype=np.float32)
        self._scalars = _ScalarState()
        self._work_bones: list[str] = list(CANONICAL_BONES)

    def reset(self) -> None:
        self._initialized = False
        self._last_ts = 0.0
        self._root.fill(0.0)
        for name in self._rotations:
            np.copyto(self._rotations[name], quat_identity())
            np.copyto(self._targets[name], quat_identity())
        self._scalars = _ScalarState()

    def _seed(self, pose: AvatarPose, timestamp_s: float) -> AvatarPose:
        np.copyto(self._root, pose.root_translation)
        for name in self._work_bones:
            tgt = pose.local_rotations.get(name)
            if tgt is not None:
                np.copyto(self._rotations[name], quat_normalize(tgt))
                np.copyto(self._targets[name], self._rotations[name])
        s = self._scalars
        s.mouth_open = pose.mouth_open
        s.smile = pose.smile
        s.blink_left = pose.blink_left
        s.blink_right = pose.blink_right
        s.gaze_x, s.gaze_y = pose.gaze_xy
        s.left_hand_openness = pose.left_hand_openness
        s.right_hand_openness = pose.right_hand_openness
        s.lower_body_blend = pose.lower_body_blend
        ms = pose.mouth_shape
        s.smile_tilt, s.pucker, s.stretch = ms.smile_tilt, ms.pucker, ms.stretch
        s.frown, s.mouth_side = ms.frown, ms.side
        self._last_ts = float(timestamp_s)
        self._initialized = True
        return pose

    def update(self, pose: AvatarPose, timestamp_s: float) -> AvatarPose:
        """Aplica transición SLERP adaptativa sobre la pose 3D objetivo."""
        cfg = self.config
        if not cfg.enabled:
            return pose

        dt = float(timestamp_s) - self._last_ts
        if not self._initialized or dt <= 1e-6 or dt > cfg.reset_gap_s:
            return self._seed(pose, timestamp_s)

        dt_eff = min(dt, cfg.max_dt_s)
        self._last_ts = float(timestamp_s)

        # 1. Rotaciones por hueso: SLERP ágil en movimientos continuos, rampa suave en saltos
        # bruscos.
        out_rotations: dict[str, np.ndarray] = {}
        for name, tgt_raw in pose.local_rotations.items():
            prev_q = self._rotations.get(name)
            tgt_q = quat_normalize(tgt_raw)
            if prev_q is None:
                out_rotations[name] = tgt_q
                continue

            # El salto se mide sobre el objetivo: medirlo contra la rotación suavizada confunde su
            # propio retraso con un salto y frena aún más los gestos rápidos (p. ej. aplaudir).
            speed = _quat_angle(self._targets[name], tgt_q) / dt_eff
            np.copyto(self._targets[name], tgt_q)
            angle = _quat_angle(prev_q, tgt_q)
            if angle < 1e-4:
                np.copyto(prev_q, tgt_q)
            else:
                prof = _BONE_PROFILES.get(name, _ARM_PROFILE)
                jump_scale = max(1e-3, prof.jump_speed_rad_s)
                jump_w = float(np.clip((speed - prof.jump_speed_rad_s) / jump_scale, 0.0, 1.0))
                tau = prof.tau + (prof.tau_jump - prof.tau) * jump_w
                alpha = 1.0 - math.exp(-dt_eff / tau)
                t = min(alpha, (prof.max_speed_rad_s * dt_eff) / angle)
                np.copyto(prev_q, quat_slerp(prev_q, tgt_q, t))
            out_rotations[name] = prev_q.copy()

        # 2. Traslación de raíz con límite de velocidad lineal.
        diff = pose.root_translation - self._root
        dist = float(np.linalg.norm(diff))
        if dist > 1e-5:
            alpha_r = 1.0 - math.exp(-dt_eff / cfg.root_tau)
            t_r = min(alpha_r, (cfg.root_max_speed_m_s * dt_eff) / dist)
            self._root += diff * t_r

        # 3. Escalares de expresión y mezcla sentado/de pie.
        a_slow = 1.0 - math.exp(-dt_eff / cfg.scalar_tau)
        a_fast = 1.0 - math.exp(-dt_eff / cfg.fast_scalar_tau)
        s = self._scalars
        s.mouth_open = _lerp_scalar(s.mouth_open, pose.mouth_open, a_fast)
        s.smile = _lerp_scalar(s.smile, pose.smile, a_slow)
        s.blink_left = _lerp_scalar(s.blink_left, pose.blink_left, a_fast)
        s.blink_right = _lerp_scalar(s.blink_right, pose.blink_right, a_fast)
        s.gaze_x = _lerp_scalar(s.gaze_x, pose.gaze_xy[0], a_fast)
        s.gaze_y = _lerp_scalar(s.gaze_y, pose.gaze_xy[1], a_fast)
        s.left_hand_openness = _lerp_scalar(s.left_hand_openness, pose.left_hand_openness, a_slow)
        s.right_hand_openness = _lerp_scalar(
            s.right_hand_openness, pose.right_hand_openness, a_slow
        )
        s.lower_body_blend = _lerp_scalar(s.lower_body_blend, pose.lower_body_blend, a_slow)
        # Gestos de la boca: los del habla (morritos, estirada, de lado) siguen al ritmo de la
        # apertura; la sonrisa torcida y las comisuras abajo, al de la sonrisa.
        ms = pose.mouth_shape
        s.smile_tilt = _lerp_scalar(s.smile_tilt, ms.smile_tilt, a_slow)
        s.pucker = _lerp_scalar(s.pucker, ms.pucker, a_fast)
        s.stretch = _lerp_scalar(s.stretch, ms.stretch, a_fast)
        s.frown = _lerp_scalar(s.frown, ms.frown, a_slow)
        s.mouth_side = _lerp_scalar(s.mouth_side, ms.side, a_fast)

        return AvatarPose(
            root_translation=self._root.copy(),
            local_rotations=out_rotations,
            mouth_open=s.mouth_open,
            smile=s.smile,
            blink_left=s.blink_left,
            blink_right=s.blink_right,
            gaze_xy=(s.gaze_x, s.gaze_y),
            left_hand_openness=s.left_hand_openness,
            right_hand_openness=s.right_hand_openness,
            lower_body_blend=s.lower_body_blend,
            mouth_shape=MouthShape(
                smile_tilt=s.smile_tilt,
                pucker=s.pucker,
                stretch=s.stretch,
                frown=s.frown,
                side=s.mouth_side,
            ),
        )
