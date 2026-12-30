"""Estado de la gráfica: un solo arreglo posible por estado y reparación sola tras un `uv run`."""

from __future__ import annotations

import pytest

from curituber.app import gpu_setup
from curituber.app.gpu_setup import GpuStatus

_BASE = {"gpu_name": "NVIDIA GeForce RTX 3050 Laptop GPU", "vram_mb": 4096, "ort_version": "1.32.0"}
_CPU = ("CPUExecutionProvider",)
_CUDA = ("CUDAExecutionProvider", "CPUExecutionProvider")


def _status(**kw: object) -> GpuStatus:
    fields: dict[str, object] = {
        **_BASE,
        "available_providers": _CPU,
        "selected_providers": _CPU,
        "ort_cpu_installed": False,
        "ort_gpu_installed": False,
        "system_cuda_libs": False,
    }
    fields.update(kw)
    return GpuStatus(**fields)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_setup, "_os", lambda: "linux")


def test_each_state_offers_exactly_the_fix_it_needs() -> None:
    # `uv run` volvió a poner el de CPU: reparar, sin descargas y con el mismo extra de antes.
    tapada = _status(ort_cpu_installed=True, ort_gpu_installed=True, system_cuda_libs=True)
    assert tapada.problem == "tapada por el ONNX Runtime de CPU"
    assert tapada.action is not None and tapada.action.kind == "repair"
    assert tapada.action.extra == "gpu" and "sin descargas" in tapada.action.hint

    # Si se activó con CUDA de PyPI, repararla con `gpu` lo borraría: se repite `cuda`.
    tapada_pip = _status(ort_cpu_installed=True, ort_gpu_installed=True, cuda_pip_installed=True)
    assert tapada_pip.action is not None and tapada_pip.action.extra == "cuda"

    sin_activar = _status(ort_cpu_installed=True, system_cuda_libs=True)
    assert sin_activar.problem == "sin activar"
    assert sin_activar.action is not None and sin_activar.action.kind == "install"
    assert sin_activar.action.extra == "gpu"  # Ya tiene CUDA en el sistema: no baja 1.5 GB

    sin_cuda = _status(ort_gpu_installed=True, available_providers=_CUDA)
    assert sin_cuda.problem == "faltan CUDA 13 y cuDNN 9"
    assert sin_cuda.action is not None and sin_cuda.action.kind == "install_cuda"
    assert sin_cuda.action.extra == "cuda"

    en_uso = _status(ort_gpu_installed=True, available_providers=_CUDA, selected_providers=_CUDA)
    assert en_uso.problem == "en uso (CUDA)" and en_uso.action is None  # Nada más que instalar

    sin_gpu = _status(gpu_name=None, vram_mb=None, ort_cpu_installed=True)
    assert sin_gpu.problem == "no hay gráfica NVIDIA" and sin_gpu.action is None


def test_background_probe_repairs_the_uv_run_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    tapada = _status(ort_cpu_installed=True, ort_gpu_installed=True, system_cuda_libs=True)
    reparada = _status(
        ort_gpu_installed=True, available_providers=_CUDA, selected_providers=_CUDA, system_cuda_libs=True
    )
    probes = iter([tapada, reparada])
    calls: list[str] = []

    def fake_probe() -> GpuStatus:
        gpu_setup._cached_status = next(probes)
        return gpu_setup._cached_status

    def fake_enable(extra: str, **_kw: object) -> tuple[bool, str]:
        calls.append(extra)
        return True, "ok"

    monkeypatch.setattr(gpu_setup, "_probe_status", fake_probe)
    monkeypatch.setattr(gpu_setup, "run_enable_gpu", fake_enable)
    monkeypatch.setattr(gpu_setup, "enable_gpu_command", lambda extra: ["uv", "sync", extra])
    monkeypatch.setattr(gpu_setup, "onnxruntime_loaded_here", lambda: False)
    monkeypatch.setattr(gpu_setup, "_cached_status", None)
    monkeypatch.setattr(gpu_setup, "_background", None)
    monkeypatch.setattr(gpu_setup, "auto_repair_message", "")

    gpu_setup.probe_in_background()
    status = gpu_setup.gpu_status()  # Espera a la reparación y devuelve el estado ya bueno
    gpu_setup.wait_ready()
    assert calls == ["gpu"] and status.using_gpu
    assert gpu_setup.auto_repair_message.startswith("Gráfica reparada")
    assert gpu_setup.background_phase() == ""


def test_windows_does_not_repair_while_onnxruntime_is_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows no deja cambiar DLL en uso: con ONNX ya cargado, lo hará el botón (con aviso)."""
    tapada = _status(ort_cpu_installed=True, ort_gpu_installed=True, system_cuda_libs=True)
    monkeypatch.setattr(gpu_setup, "_os", lambda: "win32")
    monkeypatch.setattr(gpu_setup, "_probe_status", lambda: tapada)
    monkeypatch.setattr(gpu_setup, "enable_gpu_command", lambda extra: ["uv", "sync", extra])
    monkeypatch.setattr(gpu_setup, "onnxruntime_loaded_here", lambda: True)
    monkeypatch.setattr(gpu_setup, "run_enable_gpu", lambda *a, **k: pytest.fail("no debe instalar"))
    monkeypatch.setattr(gpu_setup, "_cached_status", None)
    monkeypatch.setattr(gpu_setup, "_background", None)
    monkeypatch.setattr(gpu_setup, "auto_repair_message", "")
    gpu_setup.probe_in_background()
    gpu_setup.wait_ready()
    assert gpu_setup.auto_repair_message == ""


def test_background_probe_never_installs_what_was_not_chosen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin ONNX Runtime GPU instalado nadie eligió la gráfica: solo se comprueba, no se instala."""
    monkeypatch.setattr(gpu_setup, "_probe_status", lambda: _status(ort_cpu_installed=True))
    monkeypatch.setattr(gpu_setup, "run_enable_gpu", lambda *a, **k: pytest.fail("no debe instalar"))
    monkeypatch.setattr(gpu_setup, "_cached_status", None)
    monkeypatch.setattr(gpu_setup, "_background", None)
    monkeypatch.setattr(gpu_setup, "auto_repair_message", "")
    gpu_setup.probe_in_background()
    gpu_setup.wait_ready()
    assert gpu_setup.auto_repair_message == ""


def test_gpu_screen_shows_state_and_single_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    from curituber.app.menu import TerminalMenu

    tapada = _status(ort_cpu_installed=True, ort_gpu_installed=True, system_cuda_libs=True)
    monkeypatch.setattr(gpu_setup, "_cached_status", tapada)
    monkeypatch.setattr(gpu_setup, "_background", None)
    monkeypatch.setattr(gpu_setup, "run_enable_gpu", lambda *a, **k: pytest.fail("no debe instalar"))
    # Igual en cualquier equipo de CI: con «uv» en el PATH y sin ONNX Runtime ya cargado.
    monkeypatch.setattr(gpu_setup, "enable_gpu_command", lambda extra: ["uv", "sync", "--extra", extra])
    monkeypatch.setattr(gpu_setup, "onnxruntime_loaded_here", lambda: False)
    answers = iter(["7", "2", "n", "0", "0"])  # Gráfica -> Reparar -> «no» -> volver -> salir
    lines: list[str] = []
    menu = TerminalMenu(input_fn=lambda _: next(answers), output_fn=lines.append)
    assert menu.run() == 0
    text = "\n".join(lines)
    assert "tapada por el ONNX Runtime de CPU" in text
    assert "[2] Reparar la gráfica" in text and "Activar" not in text
    assert "No hace falta reiniciar" in text and "Reinicia" not in text
    assert "No se cambió nada." in text


def _fake_probe_run(monkeypatch: pytest.MonkeyPatch, result: object) -> None:
    """El subproceso de comprobación devuelve `result` (o lo lanza si es una excepción)."""

    def fake_run(*_a: object, **_k: object) -> object:
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(gpu_setup.subprocess, "run", fake_run)
    monkeypatch.setattr(gpu_setup, "detect_nvidia_gpu", lambda: ("RTX", 4096))
    monkeypatch.setattr(gpu_setup, "_cached_status", None)  # `_probe_status` lo rellena
    # Si el menú cargara CUDA para mirarlo, se quedaría con ~170 MB de RAM: no debe pasar.
    monkeypatch.setattr(
        gpu_setup, "_can_load", lambda *_n: pytest.fail("el menú no debe cargar CUDA")
    )


def test_probe_reads_cuda_libs_from_the_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    out = (
        "@@libs true\n"
        '@@gpu {"available": ["CUDAExecutionProvider", "CPUExecutionProvider"],'
        ' "selected": ["CUDAExecutionProvider", "CPUExecutionProvider"], "version": "1.32.0"}\n'
    )
    _fake_probe_run(monkeypatch, gpu_setup.subprocess.CompletedProcess([], 0, out, ""))
    status = gpu_setup._probe_status()
    assert status.system_cuda_libs is True
    assert status.selected_providers == _CUDA
    assert status.probe_error == ""


def test_probe_keeps_cuda_libs_when_onnxruntime_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # ONNX Runtime no importa, pero las librerías ya se contaron: el extra recomendado no cambia.
    res = gpu_setup.subprocess.CompletedProcess([], 1, "@@libs true\n", "ImportError: roto\n")
    _fake_probe_run(monkeypatch, res)
    status = gpu_setup._probe_status()
    assert status.system_cuda_libs is True
    assert status.probe_error == "ImportError: roto"
    assert status.recommended_extra == "gpu"


def test_probe_timeout_still_uses_what_was_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    timeout = gpu_setup.subprocess.TimeoutExpired(["python"], 60, output=b"@@libs true\n")
    _fake_probe_run(monkeypatch, timeout)
    assert gpu_setup._probe_status().system_cuda_libs is True
    _fake_probe_run(monkeypatch, OSError("sin python"))
    assert gpu_setup._probe_status().system_cuda_libs is False
