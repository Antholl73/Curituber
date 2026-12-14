"""Parpadeo automático con ritmo humano, para cuando no hay una cara real que seguir.

Una persona parpadea cada 2-6 s (a veces dos veces seguidas), cierra el ojo en ~80 ms y lo abre
más despacio, en ~170 ms. Un pulso regular y simétrico se nota enseguida como mecánico.
"""

from __future__ import annotations

import math

import numpy as np

_CLOSE_S = 0.08  # Bajada del párpado
_HOLD_S = 0.025  # Ojo cerrado del todo
_OPEN_S = 0.17  # Subida, más lenta que la bajada
_BLINK_S = _CLOSE_S + _HOLD_S + _OPEN_S
_GAP_RANGE_S = (2.0, 6.0)  # Pausa entre parpadeos sueltos
_DOUBLE_GAP_S = (0.12, 0.22)  # Pausa entre los dos parpadeos de un parpadeo doble
_DOUBLE_CHANCE = 0.15


class NaturalBlink:
    """Cierre del párpado en [0, 1] en cada instante; el tiempo solo avanza (`value(t)`)."""

    def __init__(self, seed: int = 7) -> None:
        self._rng = np.random.default_rng(seed)
        self._start: float | None = None  # Cuándo empieza el parpadeo en curso o el próximo
        self._second_pending = False

    def value(self, timestamp_s: float) -> float:
        """Cierre del ojo [0, 1] en `timestamp_s` (0 = abierto, 1 = cerrado)."""
        if self._start is None or timestamp_s < self._start - _GAP_RANGE_S[1] - 1.0:
            # Primera llamada, o el reloj retrocedió (nuevo flujo): se re-programa desde ahora.
            self._start = timestamp_s + float(self._rng.uniform(1.0, 3.0))
            self._second_pending = False
        while timestamp_s >= self._start + _BLINK_S:
            self._start += _BLINK_S + self._next_gap()
        return _lid_closure(timestamp_s - self._start)

    def _next_gap(self) -> float:
        """Pausa hasta el siguiente parpadeo: corta si toca el segundo de un doble."""
        if self._second_pending:
            self._second_pending = False
            return float(self._rng.uniform(*_DOUBLE_GAP_S))
        self._second_pending = bool(self._rng.random() < _DOUBLE_CHANCE)
        return float(self._rng.uniform(*_GAP_RANGE_S))


def _lid_closure(t: float) -> float:
    """Perfil de un parpado: baja rápido, se queda un instante y sube más despacio."""
    if t <= 0.0 or t >= _BLINK_S:
        return 0.0
    if t < _CLOSE_S:
        return math.sin(0.5 * math.pi * t / _CLOSE_S) ** 1.2
    if t < _CLOSE_S + _HOLD_S:
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - _CLOSE_S - _HOLD_S) / _OPEN_S))
