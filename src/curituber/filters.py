"""Filtros temporales de baja latencia para estabilizar tracking de webcam."""

from __future__ import annotations

import math
import numpy as np


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """Filtro One Euro escalar (Casiez et al., 2012) con cero asignaciones en el bucle."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, value: float, timestamp_s: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(value)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp_s)
            return self._x_prev

        dt = timestamp_s - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (value - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(timestamp_s)
        return x_hat


class VectorOneEuroFilter:
    """Filtro One Euro vectorizado en NumPy para arrays de landmarks (N, D) o vectores 1D."""

    def __init__(
        self,
        shape: tuple[int, ...],
        min_cutoff: float = 1.4,
        beta: float = 0.03,
        d_cutoff: float = 1.0,
        dtype: np.dtype = np.float32,
    ) -> None:
        self.shape = shape
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.dtype = dtype

        self._initialized = False
        self._t_prev: float = 0.0
        self._x_prev = np.zeros(shape, dtype=dtype)
        self._dx_prev = np.zeros(shape, dtype=dtype)
        self._scratch = np.zeros(shape, dtype=dtype)
        self._cutoff = np.zeros(shape, dtype=dtype)
        self._alpha = np.zeros(shape, dtype=dtype)

    def reset(self) -> None:
        self._initialized = False
        self._t_prev = 0.0
        self._x_prev.fill(0.0)
        self._dx_prev.fill(0.0)

    def __call__(self, values: np.ndarray, timestamp_s: float) -> np.ndarray:
        arr = np.asarray(values, dtype=self.dtype)
        if arr.shape != self.shape:
            raise ValueError(f"Se esperaba shape {self.shape}, recibido {arr.shape}")

        if not self._initialized:
            np.copyto(self._x_prev, arr)
            self._dx_prev.fill(0.0)
            self._t_prev = float(timestamp_s)
            self._initialized = True
            return self._x_prev

        dt = float(timestamp_s) - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        inv_dt = 1.0 / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)

        # dx = (x - x_prev) / dt
        np.subtract(arr, self._x_prev, out=self._scratch)
        self._scratch *= inv_dt

        # dx_hat = a_d * dx + (1 - a_d) * dx_prev
        self._dx_prev *= 1.0 - a_d
        self._scratch *= a_d
        self._dx_prev += self._scratch

        # cutoff = min_cutoff + beta * |dx_hat|
        np.abs(self._dx_prev, out=self._cutoff)
        self._cutoff *= self.beta
        self._cutoff += self.min_cutoff

        # r = 2 * pi * cutoff * dt ; alpha = r / (r + 1)
        self._cutoff *= 2.0 * math.pi * dt
        np.add(self._cutoff, 1.0, out=self._alpha)
        np.divide(self._cutoff, self._alpha, out=self._alpha)

        # x_hat = alpha * x + (1 - alpha) * x_prev
        np.subtract(arr, self._x_prev, out=self._scratch)
        self._scratch *= self._alpha
        self._x_prev += self._scratch

        self._t_prev = float(timestamp_s)
        return self._x_prev
