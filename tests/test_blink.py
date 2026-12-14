"""Parpadeo automático con ritmo humano."""

from __future__ import annotations

import numpy as np

from curituber.tracking.blink import NaturalBlink


def _series(seconds: float, step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    blink = NaturalBlink()
    times = np.arange(0.0, seconds, step)
    return times, np.array([blink.value(float(t)) for t in times])


def test_blinks_reach_fully_closed_and_return_to_fully_open() -> None:
    _, values = _series(60.0)
    assert values.max() == 1.0 and values.min() == 0.0
    assert 0.0 < float((values > 0.5).mean()) < 0.05  # Casi todo el tiempo, abierto


def test_blinks_are_irregular_and_come_every_two_to_six_seconds() -> None:
    times, values = _series(120.0)
    starts = times[1:][(values[1:] > 0.0) & (values[:-1] == 0.0)]
    gaps = np.diff(starts)
    assert len(starts) >= 15 and gaps.std() > 0.3  # No es un pulso regular
    singles = gaps[gaps > 1.0]
    assert singles.min() > 1.9 and singles.max() < 6.6
    assert (gaps < 0.6).any()  # Alguno es doble: dos parpadeos casi seguidos


def test_a_blink_closes_faster_than_it_opens() -> None:
    times, values = _series(10.0, step=0.002)
    peak = int(np.argmax(values >= 1.0))
    start = peak - int(np.argmax(values[:peak][::-1] == 0.0))
    first_open = peak + int(np.argmax(values[peak:] < 1.0))
    end = first_open + int(np.argmax(values[first_open:] == 0.0))
    closing, opening = times[peak] - times[start], times[end] - times[first_open]
    assert 0.04 < closing < 0.12 and opening > 1.5 * closing


def test_the_same_seed_gives_the_same_blinks_and_a_clock_reset_starts_again() -> None:
    a, b = NaturalBlink(seed=3), NaturalBlink(seed=3)
    ts = np.arange(0.0, 30.0, 0.05)
    assert [a.value(float(t)) for t in ts] == [b.value(float(t)) for t in ts]
    # Si el reloj vuelve a 0 (otro flujo de vídeo), no se queda esperando el tiempo anterior.
    assert max(a.value(float(t)) for t in np.arange(0.0, 8.0, 0.02)) == 1.0
