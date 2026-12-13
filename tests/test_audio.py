"""Pruebas unitarias del detector de lip-sync por micrófono."""

from __future__ import annotations

import math

import numpy as np

from curituber.capture.audio import compute_speech_openness


def test_speech_openness_gate_and_vowels() -> None:
    silence = np.full((1024,), 0.001, dtype=np.float32)
    _, open_sil, active_sil = compute_speech_openness(silence, noise_floor=0.008)
    assert open_sil == 0.0
    assert active_sil is False

    t = np.arange(1024, dtype=np.float32) / 48000.0
    vowel = (0.12 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    _, open_vox, active_vox = compute_speech_openness(vowel, noise_floor=0.008, gain=1.0)
    assert active_vox is True
    assert 0.3 <= open_vox <= 1.0
