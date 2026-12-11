"""Fusión mano -> brazo: une las manos detectadas con los codos y muñecas de Pose al cruzarse.

PoseLandmarker suele dejar las muñecas descruzadas (o intercambiadas) cuando un brazo tapa al otro,
mientras que HandLandmarker sí sigue cada mano. Aquí la mano manda sobre la muñeca de Pose.
"""

from __future__ import annotations

import math

import numpy as np

from curituber.core.topology import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_POSE_HAND_INDICES,
    LEFT_SHOULDER,
    LEFT_WRIST,
    POSE_LANDMARK_COUNT,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_POSE_HAND_INDICES,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.tracking.arm_slot import ArmFusionConfig, ArmSlot, ArmsOutput
from curituber.tracking.hands import HandsOutput

_WRISTS = (LEFT_WRIST, RIGHT_WRIST)
_ELBOWS = (LEFT_ELBOW, RIGHT_ELBOW)
_TORSO_PAIRS = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
)


class ArmFusion:
    """Entrega los landmarks de Pose con cada brazo terminando en su propia mano."""

    MIN_M_PER_UNIT = 1e-3

    def __init__(self, config: ArmFusionConfig | None = None) -> None:
        self._cfg = config or ArmFusionConfig()
        self._slots = (
            ArmSlot(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_POSE_HAND_INDICES, self._cfg),
            ArmSlot(
                RIGHT_SHOULDER,
                RIGHT_ELBOW,
                RIGHT_WRIST,
                RIGHT_POSE_HAND_INDICES,
                self._cfg,
            ),
        )
        self._out = ArmsOutput(
            world=np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32),
            image=np.zeros((POSE_LANDMARK_COUNT, 2), dtype=np.float32),
            visibility=np.zeros((POSE_LANDMARK_COUNT,), dtype=np.float32),
        )
        self._last_ts: float | None = None
        self._swapped = False
        self._witnesses: tuple[ArmSlot, ...] = ()  # Manos que vieron por última vez el cruce.

    def reset(self) -> None:
        self._last_ts = None
        self._swapped = False
        self._witnesses = ()
        for slot in self._slots:
            slot.reset()

    def update(
        self,
        ts_s: float,
        pose_detected: bool,
        world: np.ndarray,
        image: np.ndarray,
        visibility: np.ndarray,
        hands: HandsOutput,
        aspect: float,
    ) -> ArmsOutput:
        """Fusiona sobre buffers propios: la Pose de entrada queda intacta para el tracker."""
        out = self._out
        np.copyto(out.world, world)
        np.copyto(out.image, image)
        np.copyto(out.visibility, visibility)

        m_per_unit = _meters_per_image_unit(world, image, aspect) if pose_detected else 0.0
        if m_per_unit < self.MIN_M_PER_UNIT:
            self.reset()
            return out

        dt = 1.0 / 30.0 if self._last_ts is None else min(0.1, max(0.0, ts_s - self._last_ts))
        self._last_ts = float(ts_s)
        shoulder_width = float(np.linalg.norm(world[LEFT_SHOULDER] - world[RIGHT_SHOULDER]))
        arm_len = (self._cfg.upper_arm_ratio + self._cfg.forearm_ratio) * shoulder_width

        left, right = self._slots
        for slot, live, hand_image in (
            (left, hands.left_live, hands.left_image),
            (right, hands.right_live, hands.right_image),
        ):
            slot.observe(live, hand_image[0], image, aspect, m_per_unit, arm_len, dt)

        self._update_swap_state(aspect, m_per_unit)
        if self._swapped:
            pairs = list(zip(left.group, right.group, strict=True))
            if self._pose_elbows_swapped(aspect, m_per_unit):
                pairs.append(_ELBOWS)
            for a, b in pairs:
                for arr in (out.image, out.world, out.visibility):
                    arr[[a, b]] = arr[[b, a]]

        for slot in self._slots:
            slot.apply(out, aspect, m_per_unit, shoulder_width, dt)
        return out

    def _update_swap_state(self, aspect: float, m_per_unit: float) -> None:
        """Decide si Pose tiene las muñecas cambiadas: cada mano visible (basta una) lo delata."""
        image = self._out.image
        live = tuple(slot for slot in self._slots if slot.live)
        self._witnesses = live or self._witnesses
        direct = crossed = margin = 0.0
        for k, slot in enumerate(self._slots):
            target = slot.target(image) if slot.live else None
            if target is None:
                continue
            own, other = (
                math.hypot(
                    target[0] - float(image[wrist, 0]),
                    (target[1] - float(image[wrist, 1])) / aspect,
                )
                for wrist in (_WRISTS[k], _WRISTS[1 - k])
            )
            direct += own
            crossed += other
            margin += self._cfg.swap_margin_m / m_per_unit

        if crossed + margin < direct:
            self._swapped = True
        elif direct + margin < crossed or any(slot.moved for slot in self._witnesses):
            self._swapped = False

    def _pose_elbows_swapped(self, aspect: float, m_per_unit: float) -> bool:
        """True si cada codo cuelga del hombro contrario (Pose confundió el brazo entero)."""
        image = self._out.image
        (l_sh, r_sh), (l_el, r_el) = (LEFT_SHOULDER, RIGHT_SHOULDER), _ELBOWS

        def dist(a: int, b: int) -> float:
            return math.hypot(
                float(image[a, 0] - image[b, 0]),
                float(image[a, 1] - image[b, 1]) / aspect,
            )

        margin = self._cfg.swap_margin_m / m_per_unit
        return dist(l_sh, r_el) + dist(r_sh, l_el) + margin < dist(l_sh, l_el) + dist(r_sh, r_el)


def _meters_per_image_unit(world: np.ndarray, image: np.ndarray, aspect: float) -> float:
    """Escala metros / ancho de imagen a partir del torso, estable aunque el cuerpo gire."""
    sum_world = sum_image = 0.0
    for a, b in _TORSO_PAIRS:
        sum_world += math.hypot(float(world[a, 0] - world[b, 0]), float(world[a, 1] - world[b, 1]))
        sum_image += math.hypot(
            float(image[a, 0] - image[b, 0]), float(image[a, 1] - image[b, 1]) / aspect
        )
    return sum_world / sum_image if sum_image > 0.05 else 0.0
