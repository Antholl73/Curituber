"""Inferencia ONNX de un solo uso multiplataforma: abre sesión, ejecuta y libera RAM/VRAM."""

from __future__ import annotations

import ctypes
import gc
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort


def _has_cuda_runtime() -> bool:
    libs = (
        ("cublasLt64_13.dll", "cublasLt64_12.dll")
        if sys.platform == "win32"
        else ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so")
    )
    for name in libs:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def _select_providers(prefer_gpu: bool) -> list[str]:
    """Devuelve proveedores ONNX Runtime según SO (CUDA, DirectML, CoreML) con fallback a CPU."""
    if not prefer_gpu:
        return ["CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available and _has_cuda_runtime():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if sys.platform == "win32" and "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    if sys.platform == "darwin" and "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def run_once(model_path: Path, tensor: np.ndarray, *, prefer_gpu: bool = True) -> list[np.ndarray]:
    """Ejecuta un modelo de una entrada y descarga la sesión de RAM/VRAM inmediatamente."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    providers = _select_providers(prefer_gpu)
    try:
        session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    except Exception:
        if providers == ["CPUExecutionProvider"]:
            raise
        session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    try:
        return session.run(None, {session.get_inputs()[0].name: tensor})
    finally:
        del session
        gc.collect()
