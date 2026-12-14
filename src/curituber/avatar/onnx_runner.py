"""Inferencia ONNX de un solo uso multiplataforma: abre sesión, ejecuta y libera RAM/VRAM."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib.util
import io
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

_warned_missing_cuda = False


def _can_load(*names: str) -> bool:
    """True si alguna de las bibliotecas nativas se puede cargar (o ya estaba cargada)."""
    for name in names:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def _preload_pip_cuda() -> None:
    """Carga CUDA y cuDNN de los paquetes pip `nvidia-*` (extra `cuda`), si están instalados.

    onnxruntime no los busca solo: hay que pedírselo con `preload_dlls()`. Sin esos paquetes
    no se llama, para no llenar la consola de avisos en equipos que usan el CUDA del sistema.
    """
    if importlib.util.find_spec("nvidia") is None or not hasattr(ort, "preload_dlls"):
        return
    with contextlib.suppress(Exception), contextlib.redirect_stdout(io.StringIO()):
        ort.preload_dlls()


def _has_cuda_runtime() -> bool:
    """True si están CUDA (cuBLAS) y cuDNN 9, que el proveedor CUDA necesita para arrancar."""
    _preload_pip_cuda()
    if sys.platform == "win32":
        cuda = _can_load("cublasLt64_13.dll", "cublasLt64_12.dll")
        cudnn = _can_load("cudnn64_9.dll")
    else:
        cuda = _can_load("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so")
        cudnn = _can_load("libcudnn.so.9")
    return cuda and cudnn


def _warn_missing_cuda() -> None:
    """Avisa una vez si hay driver NVIDIA pero faltan CUDA o cuDNN (se sigue en CPU)."""
    global _warned_missing_cuda
    driver = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    if _warned_missing_cuda or not _can_load(driver):
        return
    _warned_missing_cuda = True
    print(
        "[curituber] Aviso: hay GPU NVIDIA pero no se encontraron CUDA o cuDNN 9; "
        "el importador usará la CPU. Mira «Usar la GPU» en el README."
    )


def _select_providers(prefer_gpu: bool) -> list[str]:
    """Devuelve proveedores ONNX Runtime según SO (CUDA, DirectML, CoreML) con fallback a CPU."""
    if not prefer_gpu:
        return ["CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available:
        if _has_cuda_runtime():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        _warn_missing_cuda()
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
