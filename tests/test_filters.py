"""Pruebas unitarias para filtros temporales One Euro."""

from __future__ import annotations

import numpy as np
import pytest

from curituber.core.filters import OneEuroFilter, VectorOneEuroFilter


def test_one_euro_filter_reduces_jitter_and_handles_dt_zero() -> None:
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    assert flt(0.0, 0.0) == 0.0
    assert flt(10.0, 0.0) == 0.0

    outputs = [flt(1.0 + (0.2 if i % 2 == 0 else -0.2), i * 0.033) for i in range(1, 30)]
    assert np.std(outputs[10:]) < 0.12


def test_vector_one_euro_filter_shape_and_tracking() -> None:
    flt = VectorOneEuroFilter((33, 3), min_cutoff=1.2, beta=0.03)
    arr = np.ones((33, 3), dtype=np.float32)
    out0 = flt(arr, 0.0)
    assert out0.shape == (33, 3)
    assert np.allclose(out0, 1.0)

    target = np.full((33, 3), 2.0, dtype=np.float32)
    for i in range(1, 20):
        out = flt(target, i * 0.033)
    assert np.allclose(out, 2.0, atol=0.05)

    with pytest.raises(ValueError):
        flt(np.zeros((10, 3), dtype=np.float32), 1.0)
