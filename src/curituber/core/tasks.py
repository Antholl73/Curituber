"""Tareas largas en subproceso con avance en vivo y cancelación (importar avatar y video).

Solo usa la stdlib: lo importan el menú y el modo en vivo sin cargar ONNX ni OpenCV.

Protocolo: el subproceso escribe líneas `@@progress <hechos> <total>` en stdout; el resto de la
salida se guarda para explicar el error si termina mal.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import os
import queue
import subprocess
import sys
import threading

PROGRESS_PREFIX = "@@progress "


@dataclass(frozen=True)
class ProgressEvent:
    """Avance de una fase de una tarea larga, para barras de progreso y tiempo restante.

    Con `total <= 0` la fase no sabe cuánto le falta: se muestra solo el tiempo transcurrido.
    """

    phase_index: int  # 1..phase_count
    phase_count: int
    phase_key: str  # p. ej. "segment", "render", "vision", "mesh"
    label: str  # Texto corto para el usuario (p. ej. "Máscaras SAM 2.1")
    done: int
    total: int

    @property
    def fraction(self) -> float:
        return 0.0 if self.total <= 0 else max(0.0, min(1.0, self.done / self.total))

    @property
    def indeterminate(self) -> bool:
        return self.total <= 0


class TaskCancelled(RuntimeError):
    """El usuario canceló una tarea larga (Esc dos veces o Ctrl+C)."""


class WorkerFailed(RuntimeError):
    """El subproceso terminó con error; `details` guarda su salida (con la traza)."""

    def __init__(self, message: str, details: str = "", returncode: int = 1) -> None:
        super().__init__(message)
        self.details = details
        self.returncode = returncode


def emit_progress(done: int, total: int) -> None:
    """Lado del subproceso: informa del avance al proceso que lo lanzó."""
    sys.stdout.write(f"{PROGRESS_PREFIX}{int(done)} {int(total)}\n")
    sys.stdout.flush()


def stop_process(proc: subprocess.Popen[str]) -> None:
    """Pide al subproceso que termine y, si no responde en 5 s, lo mata."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    except OSError:
        pass


def failure_reason(returncode: int, output: str) -> str:
    """Motivo en una línea: falta de memoria si el sistema lo mató, si no la última línea."""
    if returncode in (-9, 137):
        return "el sistema cerró el proceso por falta de memoria (SIGKILL)"
    lines = output.strip().splitlines()
    return lines[-1] if lines else f"código de salida {returncode}"


def run_worker_process(
    cmd: list[str],
    *,
    on_progress: Callable[[int, int], None] | None = None,
    on_idle: Callable[[], None] | None = None,
    cancel_event: threading.Event | None = None,
    cancel_message: str = "Tarea cancelada.",
) -> str:
    """Ejecuta `cmd` leyendo su avance en vivo; devuelve su salida (sin las líneas de avance).

    - `on_progress(hechos, total)` por cada línea `@@progress`.
    - `on_idle()` unas 5 veces por segundo mientras no llega nada (para refrescar un reloj).
    - `cancel_event` o Ctrl+C cortan el subproceso y lanzan `TaskCancelled(cancel_message)`.
    - Si termina con error lanza `WorkerFailed` con el motivo y toda la salida.
    """
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    # Sin búfer: stdout y stderr llegan en orden, así la última línea es el error real.
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,  # El subproceso nunca se queda con las teclas del menú
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        **kwargs,  # type: ignore[arg-type]
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def _pump() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            lines.put(raw)
        lines.put(None)

    reader = threading.Thread(target=_pump, name="curi-worker-output", daemon=True)
    reader.start()
    output: deque[str] = deque(maxlen=400)
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelled(cancel_message)
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                if on_idle is not None:
                    on_idle()
                continue
            if line is None:
                break
            if line.startswith(PROGRESS_PREFIX):
                parts = line[len(PROGRESS_PREFIX) :].split()
                if on_progress is not None and len(parts) == 2:
                    try:
                        done, total = int(parts[0]), int(parts[1])
                    except ValueError:
                        continue
                    on_progress(done, total)
                continue
            output.append(line.rstrip("\n"))
        rc = proc.wait()
    except KeyboardInterrupt as exc:
        stop_process(proc)
        raise TaskCancelled(f"{cancel_message.rstrip('.')} (Ctrl+C).") from exc
    except BaseException:
        stop_process(proc)
        raise
    finally:
        reader.join(timeout=2)
        if proc.stdout is not None:
            proc.stdout.close()

    text = "\n".join(output).strip()
    if rc != 0:
        raise WorkerFailed(failure_reason(rc, text), text, rc)
    return text
