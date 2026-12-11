"""Guardia temporal contra intercambios bruscos de muñecas en PoseLandmarker."""

from __future__ import annotations

import math
import numpy as np

from curituber.core.topology import LEFT_ELBOW, LEFT_WRIST, RIGHT_ELBOW, RIGHT_WRIST


_WRISTS = (LEFT_WRIST, RIGHT_WRIST)
_ELBOWS = (LEFT_ELBOW, RIGHT_ELBOW)


class PoseWristGuard:
    """Corrige intercambios bruscos de muñecas de Pose sin frenar un cruce real.

    Compara cada lectura cruda con la última cruda y con su *predicción* (última + velocidad).
    Contra la suavizada, que llega con retraso, un cruce rápido legítimo parecería un intercambio.
    """

    CONFIRM_FRAMES = 4
    MARGIN = 0.08
    MAX_GAP_S = 0.12
    MAX_ELBOW_JUMP = 0.14
    MIN_VISIBILITY = 0.35

    def __init__(self) -> None:
        self._wrists = np.zeros((2, 2), dtype=np.float32)
        self._elbows = np.zeros((2, 2), dtype=np.float32)
        self._velocity = np.zeros((2, 2), dtype=np.float32)
        self._last_ts: float | None = None
        self._streak = 0

    def reset(self) -> None:
        self._last_ts = None
        self._streak = 0
        self._velocity.fill(0.0)

    def apply(
        self,
        image: np.ndarray,
        world: np.ndarray,
        visibility: np.ndarray,
        ts_s: float,
    ) -> bool:
        """Corrige `image`/`world` crudos in-place; devuelve True si deshizo un intercambio."""
        if min(float(visibility[i]) for i in _WRISTS) < self.MIN_VISIBILITY:
            self.reset()
            return False

        dt = math.inf if self._last_ts is None else ts_s - self._last_ts
        if not 0.0 < dt <= self.MAX_GAP_S:
            self.reset()
            self._remember(image, ts_s)
            return False

        swapped = self._looks_swapped(image, dt) and self._streak < self.CONFIRM_FRAMES
        self._streak = self._streak + 1 if swapped else 0
        if swapped:
            for arr in (image, world):
                arr[[LEFT_WRIST, RIGHT_WRIST]] = arr[[RIGHT_WRIST, LEFT_WRIST]]

        for k, idx in enumerate(_WRISTS):
            step = np.clip((image[idx] - self._wrists[k]) / dt, -4.0, 4.0)
            self._velocity[k] = 0.5 * self._velocity[k] + 0.5 * step
        self._remember(image, ts_s)
        return swapped

    def _looks_swapped(self, image: np.ndarray, dt: float) -> bool:
        # Debe parecer intercambio frente a la predicción y frente a la última lectura: al aplaudir
        # las manos rebotan y solo la predicción, que las hace atravesarse, vería un intercambio.
        for travel, margin in ((dt, self.MARGIN), (0.0, 0.0)):
            (pred_l, pred_r) = self._wrists + self._velocity * travel
            cur_l, cur_r = image[LEFT_WRIST], image[RIGHT_WRIST]
            direct = math.dist(cur_l, pred_l) + math.dist(cur_r, pred_r)
            crossed = math.dist(cur_l, pred_r) + math.dist(cur_r, pred_l)
            if crossed + margin >= direct:
                return False
        return all(
            math.dist(image[idx], self._elbows[k]) < self.MAX_ELBOW_JUMP
            for k, idx in enumerate(_ELBOWS)
        )

    def _remember(self, image: np.ndarray, ts_s: float) -> None:
        for k in range(2):
            np.copyto(self._wrists[k], image[_WRISTS[k]])
            np.copyto(self._elbows[k], image[_ELBOWS[k]])
        self._last_ts = float(ts_s)
