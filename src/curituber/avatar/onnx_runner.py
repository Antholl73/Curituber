"""Inferencia ONNX de un solo uso: abre la sesión, ejecuta y libera la memoria al salir."""

from __future__ import annotations

import ctypes
import gc
from pathlib import Path

import numpy as np
import onnxruntime as ort


def _select_providers(prefer_gpu: bool) -> list[str]:
    """Devuelve proveedores ONNX Runtime con fallback automático silencioso a CPU."""
    if prefer_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            ctypes.CDLL("libcublasLt.so.13")
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except OSError:
            pass
    return ["CPUExecutionProvider"]


def run_once(model_path: Path, tensor: np.ndarray, *, prefer_gpu: bool = True) -> list[np.ndarray]:
    """Ejecuta un modelo de una entrada y descarga la sesión de RAM/VRAM inmediatamente."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=_select_providers(prefer_gpu)
    )
    try:
        return session.run(None, {session.get_inputs()[0].name: tensor})
    finally:
        del session
        gc.collect()
