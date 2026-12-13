"""Estado y geometría de un brazo cuya muñeca sigue a la mano detectada."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ArmFusionConfig:
    """Parámetros de la fusión mano -> brazo (tiempos en segundos, distancias en metros)."""

    rise_s: float = 0.05
    # Al perder la mano: soltar enseguida si Pose acertaba; si se equivocaba, conservar la
    # corrección
    # mientras la muñeca de Pose no se mueva (brazos cruzados con las manos ocultas).
    release_s: float = 0.04
    fall_s: float = 0.25
    memory_s: float = 5.0
    trust_s: float = 0.15  # Tiempo de mano estable para dar por equivocado a Pose.
    memory_radius_m: float = 0.12
    agree_m: float = 0.04  # Hasta aquí Pose y mano coinciden: se respeta la profundidad de Pose.
    disagree_m: float = 0.13  # Desde aquí Pose está equivocado: se reconstruye el brazo.
    swap_margin_m: float = 0.08
    max_reach_ratio: float = 1.30  # Mano más lejos que el brazo estirado = falso positivo.
    upper_arm_ratio: float = 0.80  # Largos relativos al ancho de hombros.
    forearm_ratio: float = 0.72
    wrist_visibility: float = 0.90
    elbow_visibility: float = 0.45


@dataclass
class ArmsOutput:
    """Landmarks de Pose con los brazos ya coherentes con las manos."""

    world: np.ndarray
    image: np.ndarray
    visibility: np.ndarray


class ArmSlot:
    """Estado y geometría de un brazo (parametrizado por lado)."""

    def __init__(
        self,
        shoulder: int,
        elbow: int,
        wrist: int,
        hand_points: tuple[int, ...],
        config: ArmFusionConfig,
    ) -> None:
        self._cfg = config
        self._shoulder = shoulder
        self._elbow = elbow
        self._wrist = wrist
        self.group = [wrist, *hand_points]  # Muñeca y dedos de Pose se mueven juntos.
        self._weight = 0.0
        self.live = False
        self.moved = False  # Pose se movió (o caducó la memoria) desde que se perdió la mano.
        self._lost_s = 0.0
        self._pose_error = 0.0  # 0 = Pose coincide con la mano, 1 = Pose equivocado.
        self._offset = (0.0, 0.0)
        self._pose_anchor = (0.0, 0.0)

    def reset(self) -> None:
        self._weight = 0.0
        self.live = False
        self.moved = False
        self._lost_s = 0.0
        self._pose_error = 0.0

    def observe(
        self,
        live: bool,
        hand_wrist: np.ndarray,
        image: np.ndarray,
        aspect: float,
        m_per_unit: float,
        arm_len: float,
        dt: float,
    ) -> None:
        """Actualiza la confianza en la mano (subida rápida y caída según acertaba Pose)."""
        cfg = self._cfg
        dx = float(hand_wrist[0] - image[self._shoulder, 0])
        dy = float(hand_wrist[1] - image[self._shoulder, 1])
        pose_dx = float(image[self._wrist, 0] - image[self._shoulder, 0])
        pose_dy = float(image[self._wrist, 1] - image[self._shoulder, 1])
        reach = math.hypot(dx, dy / aspect) * m_per_unit

        self.live = live and reach <= cfg.max_reach_ratio * arm_len
        if self.live:
            self._offset = (dx, dy)
            self._pose_anchor = (pose_dx, pose_dy)
            self.moved = False
            self._lost_s = 0.0
            self._weight += (1.0 - self._weight) * (1.0 - math.exp(-dt / cfg.rise_s))
            return

        self._lost_s += dt
        drift = math.hypot(
            pose_dx - self._pose_anchor[0], (pose_dy - self._pose_anchor[1]) / aspect
        )
        if drift * m_per_unit > cfg.memory_radius_m or self._lost_s > cfg.memory_s:
            self.moved = True
        if self.moved or self._pose_error < 0.5:
            tau = cfg.release_s + (cfg.fall_s - cfg.release_s) * self._pose_error
            self._weight *= math.exp(-dt / tau)

    def target(self, image: np.ndarray) -> tuple[float, float] | None:
        """Posición 2D donde la mano dice que está la muñeca (relativa al hombro)."""
        if self._weight < 0.02:
            return None
        return (
            float(image[self._shoulder, 0]) + self._offset[0],
            float(image[self._shoulder, 1]) + self._offset[1],
        )

    def apply(
        self,
        out: ArmsOutput,
        aspect: float,
        m_per_unit: float,
        shoulder_width: float,
        dt: float,
    ) -> None:
        """Lleva muñeca (2D y 3D) a la mano y ajusta el codo solo si el brazo no alcanzaría."""
        target = self.target(out.image)
        if target is None:
            return

        cfg, w = self._cfg, self._weight
        image, world, vis = out.image, out.world, out.visibility
        dx = target[0] - float(image[self._wrist, 0])
        dy = target[1] - float(image[self._wrist, 1])
        error_m = math.hypot(dx, dy / aspect) * m_per_unit
        t = min(1.0, max(0.0, (error_m - cfg.agree_m) / (cfg.disagree_m - cfg.agree_m)))
        error = t * t * (3.0 - 2.0 * t)
        if self.live:
            self._pose_error += (error - self._pose_error) * (1.0 - math.exp(-dt / cfg.trust_s))
        fix = w * error

        image[self.group, 0] += w * dx
        image[self.group, 1] += w * dy
        vis[self._wrist] = max(float(vis[self._wrist]), w * cfg.wrist_visibility)
        vis[self._elbow] = max(float(vis[self._elbow]), w * cfg.elbow_visibility)
        if fix < 1e-3:
            return

        shoulder, elbow, wrist = world[self._shoulder], world[self._elbow], world[self._wrist]
        wx = float(shoulder[0]) + (target[0] - float(image[self._shoulder, 0])) * m_per_unit
        wy = float(shoulder[1]) + (
            (target[1] - float(image[self._shoulder, 1])) / aspect * m_per_unit
        )
        # El largo del antebrazo fija la profundidad; una mano visible queda hacia la cámara (-Z).
        forearm = cfg.forearm_ratio * shoulder_width
        flat = math.hypot(wx - float(elbow[0]), wy - float(elbow[1]))
        wz = float(elbow[2]) - math.sqrt(max(0.0, forearm * forearm - flat * flat))
        goal = np.array((wx, wy, wz), dtype=np.float32)

        new_elbow = _fit_elbow(shoulder, elbow, goal, cfg.upper_arm_ratio * shoulder_width, forearm)
        elbow_shift = fix * (new_elbow - elbow)
        world[self.group] += fix * (goal - wrist)
        elbow += elbow_shift
        image[self._elbow, 0] += float(elbow_shift[0]) / m_per_unit
        image[self._elbow, 1] += float(elbow_shift[1]) / m_per_unit * aspect


def _fit_elbow(
    shoulder: np.ndarray,
    elbow: np.ndarray,
    wrist: np.ndarray,
    upper_len: float,
    lower_len: float,
) -> np.ndarray:
    """Acerca el codo lo mínimo para que hombro-codo-muñeca quepan en el largo del brazo."""
    fitted = elbow.copy()
    for _ in range(4):
        for anchor, length in ((wrist, lower_len), (shoulder, upper_len)):
            diff = fitted - anchor
            dist = float(np.linalg.norm(diff))
            if dist > length:
                fitted = anchor + diff * (length / dist)
    return fitted
