"""Manos juntas (rezar, aplaudir): decide cuándo la detección de manos deja de ser fiable.

Con las palmas en contacto HandLandmarker funde ambas manos en una y acaba sin ver ninguna, pero las
muñecas de Pose siguen siendo exactas. Aquí solo se decide el modo; `HandTracker` lo ejecuta.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
import math


Point = tuple[float, float]


class JoinMode(Enum):
    """Qué hacer con las manos en este frame."""

    NORMAL = auto()  # Separadas, o juntas pero bien detectadas: usar las detecciones.
    HOLD = auto()  # Juntas y mal detectadas: conservar su forma y seguir las muñecas de Pose.
    MIRROR = auto()  # Juntas y girando: la única mano visible marca la forma de las dos.


@dataclass(frozen=True)
class JoinedHandsConfig:
    """Umbrales de contacto; las distancias se miden en anchos de hombros."""

    join_gap: float = 0.42
    split_gap: float = 0.60  # Mayor que join_gap para no parpadear en el límite.
    stray_gap: float = 0.25  # Una mano suelta más lejos que esto de Pose no es la del contacto.
    merged_ratio: float = 0.70  # Manos más juntas de lo que dice Pose = se están fundiendo en una.
    turn_deg: float = 50.0  # Una mano fundida se desvía hasta ~30°; más que esto es un giro real.
    turn_s: float = 0.25
    blind_s: float = 1.0  # Tiempo máximo sin ver ni manos ni muñecas de Pose.
    default_shoulder_width: float = 0.28  # Si Pose no ve los hombros.


def match_wrists(
    pose_wrists: tuple[Point, Point], held_wrists: tuple[Point, Point], margin: float = 0.04
) -> tuple[Point, Point]:
    """Muñecas de Pose (izq, der) junto a su mano: en contacto Pose puede intercambiarlas."""
    (pose_l, pose_r), (left, right) = pose_wrists, held_wrists
    direct = math.dist(pose_l, left) + math.dist(pose_r, right)
    crossed = math.dist(pose_r, left) + math.dist(pose_l, right)
    return (pose_r, pose_l) if crossed + margin < direct else pose_wrists


class JoinedHands:
    """Detecta el contacto entre manos con histéresis."""

    def __init__(self, config: JoinedHandsConfig | None = None) -> None:
        self._cfg = config or JoinedHandsConfig()
        self.reset()

    def reset(self) -> None:
        self.joined = False
        self._mirror = False
        self._turn_start: float | None = None
        self._last_contact_ts = -math.inf

    def update(
        self,
        ts_s: float,
        detected: Sequence[Point],
        pose_wrists: tuple[Point, Point] | None,
        held_wrists: tuple[Point, Point] | None,
        *,
        shoulder_width: float,
        aspect: float,
        turn_deg: float = 0.0,
    ) -> JoinMode:
        """Evalúa el contacto en este frame.

        `detected`: muñecas de las manos vistas; `pose_wrists`: (izq, der) si Pose las ve;
        `held_wrists`: (izq, der) donde se siguen ambas manos, si se vieron hace poco;
        `turn_deg`: giro de la única mano vista frente a su última forma.
        """
        cfg = self._cfg
        unit = shoulder_width if shoulder_width > 0.05 else cfg.default_shoulder_width

        def gap(a: Point, b: Point) -> float:
            return math.hypot(a[0] - b[0], (a[1] - b[1]) / aspect) / unit

        hand_gap = gap(*detected) if len(detected) == 2 else None
        pose_gap = gap(*pose_wrists) if pose_wrists is not None else None
        gaps = [g for g in (hand_gap, pose_gap) if g is not None]
        if not gaps:
            # Una sola mano (o ninguna) y Pose a ciegas: solo se prolonga un contacto reciente.
            in_contact = self.joined and ts_s - self._last_contact_ts <= cfg.blind_s
        else:
            in_contact = max(gaps) <= (cfg.split_gap if self.joined else cfg.join_gap)
            if pose_wrists is not None and len(detected) == 1:
                stray = min(gap(detected[0], wrist) for wrist in pose_wrists)
                in_contact = in_contact and stray <= cfg.stray_gap
            elif not detected and not self.joined:
                # Sin manos a la vista no se inventa un contacto: debían estar ya acercándose.
                in_contact = (
                    in_contact and held_wrists is not None and gap(*held_wrists) <= cfg.split_gap
                )
            if in_contact:
                self._last_contact_ts = ts_s

        if not in_contact:
            self.reset()
            return JoinMode.NORMAL
        self.joined = True

        if hand_gap is not None and (
            pose_gap is None or hand_gap >= cfg.merged_ratio * pose_gap
        ):
            self._mirror = False
            self._turn_start = None
            return JoinMode.NORMAL

        if turn_deg < cfg.turn_deg:
            self._turn_start = None
        elif self._turn_start is None:
            self._turn_start = ts_s
        elif ts_s - self._turn_start >= cfg.turn_s:
            self._mirror = True
        return JoinMode.MIRROR if self._mirror and len(detected) == 1 else JoinMode.HOLD
