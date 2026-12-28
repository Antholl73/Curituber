"""Detección y activación de la gráfica NVIDIA (CUDA) para ONNX Runtime, sin importarlo aquí.

El menú no debe cargar ONNX Runtime (tarda y ocupa RAM), así que el estado real se consulta en
un subproceso corto con la misma lógica que usan las fases neurales (`_select_providers`).

Problema típico que resuelve: `onnxruntime` (CPU) y `onnxruntime-gpu` instalados a la vez. Ambos
escriben el mismo módulo `onnxruntime`; si el de CPU se instaló el último, tapa al de GPU y solo
aparece `CPUExecutionProvider` aunque haya gráfica y CUDA. Pasa al ejecutar `uv sync` o
`uv run` sin `--no-group cpu` en una instalación con GPU.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import ctypes
from dataclasses import dataclass
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading

_PROBE_CODE = (
    "import json, onnxruntime as ort\n"
    "from curituber.avatar.onnx_runner import _select_providers\n"
    "print('@@gpu ' + json.dumps({'available': ort.get_available_providers(),"
    " 'selected': _select_providers(True), 'version': ort.__version__}))\n"
)

_cached_status: GpuStatus | None = None
_probe_lock = threading.Lock()  # El menú puede comprobarla en segundo plano a la vez
_background: threading.Thread | None = None


@dataclass(frozen=True)
class GpuStatus:
    """Estado de la aceleración por gráfica para las fases neurales (ONNX Runtime)."""

    gpu_name: str | None  # Nombre de la gráfica NVIDIA (nvidia-smi) o None
    vram_mb: int | None
    available_providers: tuple[str, ...]
    selected_providers: tuple[str, ...]  # Lo que usaría `prefer_gpu=True` ahora mismo
    ort_version: str
    ort_cpu_installed: bool  # Paquete `onnxruntime` (solo CPU)
    ort_gpu_installed: bool  # Paquete `onnxruntime-gpu`
    system_cuda_libs: bool  # CUDA (cuBLAS) + cuDNN 9 del sistema
    probe_error: str = ""

    @property
    def accelerator(self) -> str | None:
        """Proveedor acelerado que se usaría (`CUDAExecutionProvider`, DirectML, CoreML) o None."""
        for prov in self.selected_providers:
            if prov != "CPUExecutionProvider":
                return prov
        return None

    @property
    def using_gpu(self) -> bool:
        return self.accelerator is not None

    @property
    def has_conflict(self) -> bool:
        """El ONNX Runtime de CPU está instalado junto al de GPU y lo tapa."""
        return (
            self.ort_cpu_installed
            and self.ort_gpu_installed
            and "CUDAExecutionProvider" not in self.available_providers
        )

    @property
    def can_enable(self) -> bool:
        """Hay gráfica NVIDIA (Linux/Windows) pero ONNX Runtime todavía no la usa."""
        return (
            self.gpu_name is not None
            and sys.platform in ("linux", "win32")
            and self.accelerator != "CUDAExecutionProvider"
        )

    @property
    def recommended_extra(self) -> str:
        """`gpu` si CUDA 13 y cuDNN 9 ya están en el sistema; si no, `cuda` (los baja con pip)."""
        return "gpu" if self.system_cuda_libs else "cuda"

    def summary(self) -> str:
        """Una línea para el usuario."""
        if self.accelerator == "CUDAExecutionProvider":
            vram = f", {self.vram_mb} MB" if self.vram_mb else ""
            return f"Usando la gráfica {self.gpu_name or 'NVIDIA'}{vram} (CUDA)."
        if self.accelerator is not None:
            return f"Usando aceleración {self.accelerator.replace('ExecutionProvider', '')}."
        if self.gpu_name is None:
            return "No se detectó gráfica NVIDIA: se usa la CPU."
        if self.has_conflict:
            return (
                f"Hay gráfica {self.gpu_name}, pero el ONNX Runtime de CPU tapa al de GPU: "
                "se usa la CPU."
            )
        if not self.ort_gpu_installed:
            return f"Hay gráfica {self.gpu_name}, pero falta ONNX Runtime GPU: se usa la CPU."
        return f"Hay gráfica {self.gpu_name}, pero faltan CUDA o cuDNN 9: se usa la CPU."


def _dist_installed(name: str) -> bool:
    try:
        metadata.version(name)
        return True
    except metadata.PackageNotFoundError:
        return False


def _can_load(*names: str) -> bool:
    for name in names:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def _system_cuda_libs() -> bool:
    if sys.platform == "win32":
        return _can_load("cublasLt64_13.dll") and _can_load("cudnn64_9.dll")
    if sys.platform.startswith("linux"):
        return _can_load("libcublasLt.so.13") and _can_load("libcudnn.so.9")
    return False


def _creationflags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if sys.platform == "win32" else 0


def detect_nvidia_gpu() -> tuple[str | None, int | None]:
    """Nombre y VRAM (MB) de la primera gráfica NVIDIA según `nvidia-smi` (None si no hay)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None, None
    try:
        res = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
            creationflags=_creationflags(),
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    line = (res.stdout or "").strip().splitlines()
    if res.returncode != 0 or not line:
        return None, None
    parts = [p.strip() for p in line[0].split(",")]
    name = parts[0] or None
    vram = None
    if len(parts) > 1:
        with contextlib.suppress(ValueError):
            vram = int(float(parts[1]))
    return name, vram


def _probe_onnxruntime() -> tuple[tuple[str, ...], tuple[str, ...], str, str]:
    try:
        res = subprocess.run(
            [sys.executable, "-c", _PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            stdin=subprocess.DEVNULL,
            creationflags=_creationflags(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (), ("CPUExecutionProvider",), "", str(exc)
    for line in (res.stdout or "").splitlines():
        if line.startswith("@@gpu "):
            try:
                data = json.loads(line[len("@@gpu ") :])
            except json.JSONDecodeError:
                break
            return (
                tuple(data.get("available", ())),
                tuple(data.get("selected", ("CPUExecutionProvider",))),
                str(data.get("version", "")),
                "",
            )
    err = (res.stderr or res.stdout or "").strip().splitlines()
    return (), ("CPUExecutionProvider",), "", (err[-1] if err else f"código {res.returncode}")


def gpu_status(*, refresh: bool = False) -> GpuStatus:
    """Estado actual (cacheado en el proceso; `refresh=True` vuelve a consultarlo)."""
    with _probe_lock:
        if _cached_status is not None and not refresh:
            return _cached_status
        return _probe_status()


def probe_in_background() -> None:
    """Empieza a comprobar la gráfica en un hilo (el menú no espera; ver `probing()`)."""
    global _background
    if _cached_status is not None or probing():
        return
    _background = threading.Thread(target=gpu_status, name="curi-gpu-probe", daemon=True)
    _background.start()


def probing() -> bool:
    return _background is not None and _background.is_alive()


def _probe_status() -> GpuStatus:
    global _cached_status
    name, vram = detect_nvidia_gpu()
    available, selected, version, err = _probe_onnxruntime()
    _cached_status = GpuStatus(
        gpu_name=name,
        vram_mb=vram,
        available_providers=available,
        selected_providers=selected,
        ort_version=version,
        ort_cpu_installed=_dist_installed("onnxruntime"),
        ort_gpu_installed=_dist_installed("onnxruntime-gpu"),
        system_cuda_libs=_system_cuda_libs(),
        probe_error=err,
    )
    return _cached_status


def project_root() -> Path | None:
    """Carpeta del proyecto (con `pyproject.toml` y `uv.lock`) si Curituber corre desde el código."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "curituber").is_dir():
            return parent
    return None


def enable_gpu_command(extra: str) -> list[str] | None:
    """Comando `uv` que deja solo ONNX Runtime GPU instalado (None si no hay `uv` o proyecto)."""
    uv = shutil.which("uv")
    if uv is None or project_root() is None:
        return None
    return [
        uv,
        "sync",
        "--no-group",
        "cpu",
        "--extra",
        extra,
        "--reinstall-package",
        "onnxruntime-gpu",
    ]


def onnxruntime_loaded_here() -> bool:
    """True si este proceso ya importó ONNX Runtime (habría que reiniciar para usar la GPU)."""
    return "onnxruntime" in sys.modules


def run_enable_gpu(
    extra: str,
    *,
    on_line: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Ejecuta `uv sync --no-group cpu --extra <extra>` y devuelve `(ok, mensaje)`."""
    cmd = enable_gpu_command(extra)
    root = project_root()
    if cmd is None or root is None:
        return False, "No se encontró `uv` o la carpeta del proyecto para reinstalar ONNX Runtime."
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_creationflags(),
        )
    except OSError as exc:
        return False, f"No se pudo ejecutar uv: {exc}"
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.rstrip()
        if not text:
            continue
        tail.append(text)
        del tail[:-40]
        if on_line is not None:
            on_line(text)
    rc = proc.wait()
    if rc != 0:
        return False, "\n".join(tail[-12:]) or f"uv terminó con código {rc}"
    return True, "ONNX Runtime GPU instalado."
