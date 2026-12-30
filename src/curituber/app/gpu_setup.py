"""Detección y activación de la gráfica NVIDIA (CUDA) para ONNX Runtime, sin importarlo aquí.

El menú no debe cargar ONNX Runtime (tarda y ocupa RAM), así que el estado real se consulta en
un subproceso corto con la misma lógica que usan las fases neurales (`_select_providers`).

Problema típico que resuelve: `onnxruntime` (CPU) y `onnxruntime-gpu` instalados a la vez. Ambos
escriben el mismo módulo `onnxruntime`; si el de CPU se instaló el último, tapa al de GPU y solo
aparece `CPUExecutionProvider` aunque haya gráfica y CUDA. Pasa con cada `uv run` (o `uv sync`
sin `--no-group cpu`) en una instalación con GPU: uv vuelve a poner el grupo `cpu` por defecto y
no quita el de GPU. Como tener `onnxruntime-gpu` instalado ya dice que se eligió la gráfica, el
menú lo repara solo al arrancar (`probe_in_background`), sin preguntar y sin descargar nada.

Nada de esto pide reiniciar: la importación, los puntos propuestos, el selector de personajes y
el video cargan ONNX Runtime en subprocesos nuevos; el proceso del menú nunca lo carga.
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

# El subproceso mira también si están CUDA y cuDNN del sistema, y lo cuenta en su propia línea
# (`@@libs`) para que llegue aunque luego falle ONNX Runtime. Cargarlas para comprobarlo dentro
# del menú dejaba ~170 MB de RAM ocupados hasta cerrarlo (libcublasLt no se puede descargar), y
# esa RAM pasaba también al modo en vivo, que corre en el mismo proceso. Se miran antes de importar
# ONNX Runtime para no confundirlas con las de PyPI que él precarga (`preload_dlls`).
_PROBE_CODE = (
    "import json\n"
    "from curituber.app.gpu_setup import _system_cuda_libs\n"
    "print('@@libs ' + json.dumps(_system_cuda_libs()), flush=True)\n"
    "import onnxruntime as ort\n"
    "from curituber.avatar.onnx_runner import _select_providers\n"
    "print('@@gpu ' + json.dumps({'available': ort.get_available_providers(),"
    " 'selected': _select_providers(True), 'version': ort.__version__}))\n"
)

_cached_status: GpuStatus | None = None
_probe_lock = threading.Lock()  # El menú puede comprobarla en segundo plano a la vez
_background: threading.Thread | None = None
_phase = ""  # "comprobando" / "reparando" mientras trabaja el hilo de fondo
auto_repair_message = ""  # Resultado de la reparación automática (el menú lo muestra una vez)

# Paquete que solo instala el extra `cuda` (CUDA y cuDNN desde PyPI): dice qué extra repetir.
_CUDA_PIP_MARKER = "nvidia-cudnn-cu13"
_CUDA_DOWNLOAD_NOTE = "unos 1.5 GB la primera vez"


@dataclass(frozen=True)
class GpuAction:
    """Lo que puede hacer el botón de la gráfica ahora mismo, contado sin jerga."""

    kind: str  # "repair" | "install" | "install_cuda"
    label: str  # Texto del botón
    hint: str  # Pista corta al lado del botón
    extra: str  # Extra de `uv sync` que se instalará (`gpu` o `cuda`)
    steps: tuple[str, ...]  # Qué va a pasar, para la pantalla de confirmación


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
    cuda_pip_installed: bool = False  # CUDA y cuDNN instalados desde PyPI (extra `cuda`)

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
            and _os() in ("linux", "win32")
            and self.accelerator != "CUDAExecutionProvider"
        )

    @property
    def recommended_extra(self) -> str:
        """`gpu` si CUDA 13 y cuDNN 9 ya están en el sistema; si no, `cuda` (los baja con pip)."""
        return "gpu" if self.system_cuda_libs else "cuda"

    @property
    def installed_extra(self) -> str:
        """El extra con el que se activó la gráfica (repararla con otro borraría CUDA de PyPI)."""
        if self.cuda_pip_installed:
            return "cuda"
        return self.recommended_extra

    @property
    def problem(self) -> str:
        """Estado en pocas palabras: en uso, tapada, sin activar, sin CUDA o sin gráfica."""
        if self.accelerator == "CUDAExecutionProvider":
            return "en uso (CUDA)"
        if self.accelerator is not None:
            return f"en uso ({self.accelerator.replace('ExecutionProvider', '')})"
        if self.gpu_name is None:
            return "no hay gráfica NVIDIA"
        if _os() not in ("linux", "win32"):
            return "este sistema no usa CUDA"
        if self.has_conflict:
            return "tapada por el ONNX Runtime de CPU"
        if not self.ort_gpu_installed:
            return "sin activar"
        return "faltan CUDA 13 y cuDNN 9"

    @property
    def action(self) -> GpuAction | None:
        """El único arreglo que tiene sentido ahora (None si ya va o no se puede)."""
        if not self.can_enable:
            return None
        if self.has_conflict:
            extra = self.installed_extra
            return GpuAction(
                "repair",
                "Reparar la gráfica",
                "unos segundos, sin descargas",
                extra,
                (
                    "Se quita el ONNX Runtime de CPU que tapa al de la gráfica.",
                    "No descarga nada: el de la gráfica ya está instalado.",
                ),
            )
        if not self.ort_gpu_installed:
            extra = self.recommended_extra
            size = (
                "usa el CUDA 13 y cuDNN 9 que ya tienes"
                if extra == "gpu"
                else f"descarga CUDA y cuDNN, {_CUDA_DOWNLOAD_NOTE}"
            )
            return GpuAction(
                "install",
                "Activar la gráfica",
                "instala ONNX Runtime GPU",
                extra,
                ("Se cambia el ONNX Runtime de CPU por el de la gráfica.", f"Instalación: {size}."),
            )
        return GpuAction(
            "install_cuda",
            "Instalar CUDA y cuDNN",
            _CUDA_DOWNLOAD_NOTE,
            "cuda",
            (
                "ONNX Runtime GPU ya está, pero no encuentra CUDA 13 y cuDNN 9.",
                f"Se instalan dentro de Curituber desde PyPI ({_CUDA_DOWNLOAD_NOTE}).",
            ),
        )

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


def _os() -> str:
    """Sistema operativo (aparte para que los tests prueben los estados de Linux en cualquiera)."""
    return sys.platform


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
    """CUDA (cuBLAS) y cuDNN 9 del sistema. Las carga para mirarlas: llamar solo en `_PROBE_CODE`."""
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


def _parse_cuda_libs(output: str | bytes | None) -> bool:
    """Lo que contó el subproceso en su línea `@@libs` (False si no llegó a contarlo)."""
    if isinstance(output, bytes):  # `TimeoutExpired` trae bytes aunque se pidiera texto
        output = output.decode("utf-8", "replace")
    for line in (output or "").splitlines():
        if line.startswith("@@libs "):
            with contextlib.suppress(json.JSONDecodeError):
                return bool(json.loads(line[len("@@libs ") :]))
    return False


def _probe_onnxruntime() -> tuple[tuple[str, ...], tuple[str, ...], str, str, bool]:
    """Proveedores, versión y error de ONNX Runtime, y si hay CUDA y cuDNN del sistema.

    Todo sale de un subproceso corto: el menú no carga ni ONNX Runtime ni las librerías CUDA.
    """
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
    except subprocess.TimeoutExpired as exc:  # Lo que ya contó (las librerías) sigue valiendo
        return (), ("CPUExecutionProvider",), "", str(exc), _parse_cuda_libs(exc.stdout)
    except (OSError, subprocess.SubprocessError) as exc:
        return (), ("CPUExecutionProvider",), "", str(exc), False
    cuda_libs = _parse_cuda_libs(res.stdout)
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
                cuda_libs,
            )
    err = (res.stderr or res.stdout or "").strip().splitlines()
    error = err[-1] if err else f"código {res.returncode}"
    return (), ("CPUExecutionProvider",), "", error, cuda_libs


def gpu_status(*, refresh: bool = False) -> GpuStatus:
    """Estado actual (cacheado en el proceso; `refresh=True` vuelve a consultarlo).

    Si el hilo de fondo está reparando, espera a que acabe y devuelve el estado ya reparado.
    """
    with _probe_lock:
        if _cached_status is not None and not refresh:
            return _cached_status
        return _probe_status()


def probe_in_background(*, auto_repair: bool = True) -> None:
    """Comprueba la gráfica en un hilo y, si un `uv run` la tapó, la repara (ver `probing()`)."""
    global _background
    if _cached_status is not None or probing():
        return
    _background = threading.Thread(
        target=_probe_and_repair, args=(auto_repair,), name="curi-gpu-probe", daemon=True
    )
    _background.start()


def probing() -> bool:
    return _background is not None and _background.is_alive()


def background_phase() -> str:
    """«comprobando» o «reparando» mientras trabaja el hilo de fondo; vacío si no hay nada."""
    return _phase if probing() else ""


def wait_ready(timeout: float | None = None) -> None:
    """Espera a que termine la comprobación o reparación de fondo (antes de lanzar ONNX)."""
    if _background is not None:
        _background.join(timeout)


def _probe_and_repair(auto_repair: bool) -> None:
    global _phase, auto_repair_message
    with _probe_lock:
        _phase = "comprobando"
        status = _probe_status()
        action = status.action
        if not auto_repair or action is None or action.kind != "repair":
            return
        if enable_gpu_command(action.extra) is None:
            return
        if _os() == "win32" and onnxruntime_loaded_here():
            return  # Windows no deja cambiar DLL cargadas: lo hará el botón con Curituber cerrado
        _phase = "reparando"
        ok, msg = run_enable_gpu(action.extra)
        fixed = _probe_status()
        if ok and fixed.using_gpu:
            auto_repair_message = (
                "Gráfica reparada: un «uv run» había vuelto a poner el ONNX Runtime de CPU. "
                "Abre Curituber con ./scripts/menu.sh para que no pase."
            )
        else:
            detail = msg.splitlines()[-1] if (not ok and msg) else fixed.problem
            auto_repair_message = f"No se pudo reparar la gráfica sola ({detail}): mira «Gráfica»."


def _probe_status() -> GpuStatus:
    global _cached_status
    name, vram = detect_nvidia_gpu()
    available, selected, version, err, cuda_libs = _probe_onnxruntime()
    _cached_status = GpuStatus(
        gpu_name=name,
        vram_mb=vram,
        available_providers=available,
        selected_providers=selected,
        ort_version=version,
        ort_cpu_installed=_dist_installed("onnxruntime"),
        ort_gpu_installed=_dist_installed("onnxruntime-gpu"),
        system_cuda_libs=cuda_libs,
        probe_error=err,
        cuda_pip_installed=_dist_installed(_CUDA_PIP_MARKER),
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
