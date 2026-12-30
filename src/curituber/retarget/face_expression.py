"""Expresión de la boca del avatar a partir de los gestos de MediaPipe (modo en vivo).

- **Cara neutra (tecla C):** a mucha gente MediaPipe le marca algo de sonrisa, morritos o boca de
  lado con la cara seria. Al calibrar se guardan esos valores y se restan, reescalando el resto
  del recorrido a [0, 1]; así la cara seria de cada uno es el reposo del avatar.
- **Umbrales y ganancias** medidos en clips con gente hablando: morritos 0,87–0,95 con los labios
  fruncidos y «O» abierta 0,5–0,66; boca estirada 0,2–0,37. Las comisuras abajo llegan a ~0,15
  con caras serias o la cabeza echada atrás, y la boca de lado a 0,3–0,36 con la cabeza ladeada
  o girada: por eso ambas empiezan tarde y la boca de lado se apaga con la cabeza girada o
  ladeada.
- Los gestos que se contradicen se reparten: sonriendo no se bajan las comisuras y con morritos
  la boca no se estira.

Sin gestos de cara (modo video, que solo da apertura) todo queda en reposo y la apertura y la
sonrisa salen tal cual entran.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from curituber.core.types import MouthShape, TrackingFrame

NEUTRAL_KEYS: tuple[str, ...] = (
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthPucker",
    "mouthFunnel",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthLeft",
    "mouthRight",
)
NEUTRAL_MOUTH_OPEN = "mouthOpen"  # Apertura vista en la cara (`TrackingFrame.face_mouth_open`)
# Calibrar con un gesto muy marcado no debe anular ese gesto entero.
_NEUTRAL_MAX = 0.5
_NEUTRAL_MOUTH_MAX = 0.3

_TILT_DEAD = 0.06  # Media diferencia entre comisuras que aún cuenta como sonrisa simétrica
_PUCKER = (0.10, 0.75)  # (empieza, llega a 1)
_FUNNEL = (0.15, 0.60)
_STRETCH = (0.06, 0.40)
_FROWN = (0.12, 0.40)
_SIDE = (0.20, 0.65)
_SIDE_YAW_DEG = (15.0, 35.0)  # Con la cabeza girada más que esto, la boca de lado se apaga
_SIDE_ROLL_DEG = (8.0, 20.0)  # Ídem con la cabeza ladeada


@dataclass(frozen=True)
class FaceExpression:
    """Apertura, sonrisa y demás gestos de la boca listos para el avatar."""

    mouth_open: float
    smile: float
    shape: MouthShape = field(default_factory=MouthShape)


def capture_face_neutral(frame: TrackingFrame) -> dict[str, float] | None:
    """Gestos de la cara en reposo de este frame (None si no se ve la cara)."""
    if not frame.face_detected:
        return None
    neutral = {key: float(frame.face_blendshapes.get(key, 0.0)) for key in NEUTRAL_KEYS}
    neutral[NEUTRAL_MOUTH_OPEN] = float(frame.face_mouth_open)
    return neutral


def _relative(value: float, rest: float, cap: float) -> float:
    """`value` sin la parte que ya había en reposo, reescalado a [0, 1]."""
    r = min(max(float(rest), 0.0), cap)
    return float(np.clip((float(value) - r) / (1.0 - r), 0.0, 1.0))


def _ramp(value: float, span: tuple[float, float]) -> float:
    start, full = span
    return float(np.clip((value - start) / (full - start), 0.0, 1.0))


def face_expression(
    blendshapes: Mapping[str, float],
    mouth_open: float,
    neutral: Mapping[str, float] | None = None,
    *,
    head_yaw_deg: float = 0.0,
    head_roll_deg: float = 0.0,
) -> FaceExpression:
    """Traduce los gestos de MediaPipe a la boca del avatar (restando `neutral` si lo hay)."""
    rest = neutral or {}

    def g(key: str) -> float:
        return _relative(blendshapes.get(key, 0.0), rest.get(key, 0.0), _NEUTRAL_MAX)

    smile_l, smile_r = g("mouthSmileLeft"), g("mouthSmileRight")
    smile = 0.5 * (smile_l + smile_r)
    half_diff = 0.5 * (smile_l - smile_r)
    tilt = float(np.sign(half_diff)) * max(0.0, abs(half_diff) - _TILT_DEAD)

    pucker = max(_ramp(g("mouthPucker"), _PUCKER), _ramp(g("mouthFunnel"), _FUNNEL))
    stretch = _ramp(0.5 * (g("mouthStretchLeft") + g("mouthStretchRight")), _STRETCH)
    frown = _ramp(0.5 * (g("mouthFrownLeft") + g("mouthFrownRight")), _FROWN)
    side = _ramp(g("mouthLeft"), _SIDE) - _ramp(g("mouthRight"), _SIDE)
    side *= 1.0 - _ramp(abs(head_yaw_deg), _SIDE_YAW_DEG)
    side *= 1.0 - _ramp(abs(head_roll_deg), _SIDE_ROLL_DEG)

    shape = MouthShape(
        smile_tilt=float(np.clip(tilt, -1.0, 1.0)),
        pucker=pucker,
        stretch=stretch * (1.0 - pucker),
        frown=frown * (1.0 - smile),
        side=float(np.clip(side, -1.0, 1.0)),
    )
    opening = _relative(mouth_open, rest.get(NEUTRAL_MOUTH_OPEN, 0.0), _NEUTRAL_MOUTH_MAX)
    return FaceExpression(mouth_open=opening, smile=smile, shape=shape)
