"""Apertura de la boca a partir de los puntos y gestos de MediaPipe FaceLandmarker.

Común al modo en vivo y al de video. Solo cálculo (numpy): no carga MediaPipe.
- `jawOpen` casi nunca da falsos positivos, pero se queda en ~0 con la cabeza echada hacia
  atrás aunque la boca esté muy abierta.
- La separación de los labios por dentro, respecto al ancho de la boca, sí lo ve. Con la boca
  cerrada ronda 0.01–0.06; al sonreír enseñando los dientes los labios se separan sin bajar la
  mandíbula, así que la sonrisa sube el umbral.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

# Índices de MediaPipe FaceLandmarker (478 puntos).
LM_NOSE_TIP = 1
LM_LIP_TOP_INNER = 13
LM_LIP_BOTTOM_INNER = 14
LM_MOUTH_LEFT_INNER = 78
LM_MOUTH_RIGHT_INNER = 308

_GAP_CLOSED = 0.06
_GAP_SMILE = 0.25
_GAP_RANGE = 0.45
_JAW_CLOSED = 0.08
_JAW_RANGE = 0.50


def lip_gap_ratio(landmarks: np.ndarray) -> float:
    """Separación interior de los labios / ancho de la boca; `landmarks` (478, 2|3) en una escala."""
    gap = float(np.linalg.norm(landmarks[LM_LIP_TOP_INNER] - landmarks[LM_LIP_BOTTOM_INNER]))
    width = float(np.linalg.norm(landmarks[LM_MOUTH_LEFT_INNER] - landmarks[LM_MOUTH_RIGHT_INNER]))
    return gap / max(1e-6, width)


def openness_from_lips(ratio: float, blendshapes: Mapping[str, float]) -> float:
    """Apertura `[0, 1]` con la separación de los labios (`lip_gap_ratio`) y los gestos."""
    smile = 0.5 * (blendshapes.get("mouthSmileLeft", 0.0) + blendshapes.get("mouthSmileRight", 0.0))
    by_lips = (ratio - _GAP_CLOSED - _GAP_SMILE * smile) / _GAP_RANGE
    by_jaw = (blendshapes.get("jawOpen", 0.0) - _JAW_CLOSED) / _JAW_RANGE
    return float(np.clip(max(by_lips, by_jaw), 0.0, 1.0))


def mouth_openness(landmarks: np.ndarray, blendshapes: Mapping[str, float]) -> float:
    """Apertura `[0, 1]` de una cara: `landmarks` (478, 3) con x, y, z en la misma escala."""
    return openness_from_lips(lip_gap_ratio(landmarks), blendshapes)
