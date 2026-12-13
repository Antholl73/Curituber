"""Captura de audio ligera para lip-sync híbrido por micrófono."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Self

import numpy as np
import sounddevice as sd

from curituber.core.types import MicState


@dataclass(frozen=True)
class MicConfig:
    """Configuración del detector de voz para apertura de boca."""

    device: int | str | None = None
    gain: float = 1.0
    noise_floor_init: float = 0.008
    attack: float = 0.55
    release: float = 0.25


def _log_compress(value: float, scale: float = 0.065) -> float:
    if value <= 0.0:
        return 0.0
    return float(np.log1p(value / scale) / np.log1p(1.0 / scale * 0.25))


def compute_speech_openness(
    samples: np.ndarray,
    noise_floor: float,
    gain: float = 1.0,
) -> tuple[float, float, bool]:
    """Calcula (rms, apertura_boca [0..1], voz_activa) sobre un bloque mono float32."""
    if samples.size < 2:
        return 0.0, 0.0, False

    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float32))))
    gate = max(0.003, noise_floor * 1.8)
    if rms <= gate:
        return rms, 0.0, False

    zcr = float(np.mean((samples[:-1] * samples[1:]) < 0.0))
    vowel_factor = float(np.clip(1.15 - zcr * 1.6, 0.45, 1.0))

    signal = max(0.0, (rms - gate) * gain)
    norm = _log_compress(signal, scale=0.065)
    openness = float(np.clip(norm * vowel_factor, 0.0, 1.0))
    return rms, openness, openness > 0.03


class MicLipSync:
    """Flujo de entrada de micrófono en segundo plano."""

    def __init__(self, config: MicConfig | None = None) -> None:
        self.config = config or MicConfig()
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()
        self._noise_floor = self.config.noise_floor_init
        self._mouth_open = 0.0
        self._last_rms = 0.0
        self._available = False

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        _time_info: object,
        _status: object,
    ) -> None:
        if frames <= 0:
            return
        mono = indata[:, 0] if indata.ndim > 1 else indata
        rms, target_open, _ = compute_speech_openness(
            mono, self._noise_floor, gain=self.config.gain
        )

        if target_open <= 0.02:
            self._noise_floor = 0.98 * self._noise_floor + 0.02 * max(0.002, rms)

        alpha = self.config.attack if target_open > self._mouth_open else self.config.release
        new_open = self._mouth_open + (target_open - self._mouth_open) * alpha

        with self._lock:
            self._last_rms = rms
            self._mouth_open = float(np.clip(new_open, 0.0, 1.0))

    def start(self) -> MicLipSync:
        try:
            dev_info = sd.query_devices(self.config.device, kind="input")
            samplerate = int(dev_info.get("default_samplerate", 48000) or 48000)
            blocksize = max(256, int(samplerate * 0.02))
            stream = sd.InputStream(
                device=self.config.device,
                channels=1,
                samplerate=samplerate,
                blocksize=blocksize,
                dtype="float32",
                callback=self._callback,
            )
            stream.start()
            self._stream = stream
            self._available = True
        except Exception as exc:  # noqa: BLE001 - sin micrófono se sigue con lip-sync por cámara
            print(f"[curituber] Aviso: micrófono no disponible ({exc}); lip-sync solo por cámara.")
            self._stream = None
            self._available = False
        return self

    def read(self) -> MicState:
        if not self._available:
            return MicState(active=False, rms=0.0, mouth_open=0.0)
        with self._lock:
            return MicState(
                active=True,
                rms=self._last_rms,
                mouth_open=self._mouth_open,
            )

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._available = False

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()
