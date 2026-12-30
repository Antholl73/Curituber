"""El selector de personajes del video en un proceso aparte, para que su RAM vuelva al sistema.

SAM 2.1 (ONNX Runtime) y, con la gráfica, CUDA se quedan con la memoria del proceso que los
cargó hasta que ese proceso termina. Dentro del menú eran ~1,4 GB con GPU (~280 MB con CPU) que
seguían ocupados después de elegir, también durante el modo en vivo. Aquí la ventana corre en
un subproceso (`python -m curituber.app.picker_process`) que, al cerrarse, lo devuelve todo.

Lo que se elige es exactamente lo mismo: los datos van y vuelven en JSON, que guarda los
números con todos sus decimales. Este módulo no importa nada pesado (ni GLFW, ni OpenCV, ni
ONNX Runtime): solo el subproceso carga `video_picker`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from curituber.app.video_picker_model import AvatarOption
from curituber.assets.models import SAM21_MODEL_KEYS, ensure_models
from curituber.core.tasks import TaskCancelled, WorkerFailed, run_worker_process
from curituber.video.contracts import Shot, SwapMode, TargetSpec

_WORKER_MODULE = "curituber.app.picker_process"


class PickerError(WorkerFailed):
    """El selector de personajes falló en su subproceso (`details` guarda su salida)."""


def encode_request(
    video_path: Path,
    shots: list[Shot],
    avatars: list[AvatarOption],
    *,
    default_mode: SwapMode,
    initial_targets: list[TargetSpec] | None,
    models_dir: Path | None,
    prefer_gpu: bool,
) -> dict[str, Any]:
    """Argumentos de `video_picker.pick_video_targets` como JSON (ver `decode_request`)."""
    return {
        "video_path": str(video_path),
        "shots": [s.to_dict() for s in shots],
        "avatars": [{"name": a.name, "glb_path": str(a.glb_path)} for a in avatars],
        "default_mode": default_mode,
        "initial_targets": (
            None if initial_targets is None else [t.to_dict() for t in initial_targets]
        ),
        "models_dir": None if models_dir is None else str(models_dir),
        "prefer_gpu": bool(prefer_gpu),
    }


def decode_request(data: dict[str, Any]) -> dict[str, Any]:
    """Lo contrario de `encode_request`: los argumentos tal y como se pasaron."""
    raw_targets = data["initial_targets"]
    return {
        "video_path": Path(data["video_path"]),
        "shots": [Shot.from_dict(s) for s in data["shots"]],
        "avatars": [AvatarOption(a["name"], Path(a["glb_path"])) for a in data["avatars"]],
        "default_mode": "head" if data["default_mode"] == "head" else "body",
        "initial_targets": (
            None if raw_targets is None else [TargetSpec.from_dict(t) for t in raw_targets]
        ),
        "models_dir": None if data["models_dir"] is None else Path(data["models_dir"]),
        "prefer_gpu": bool(data["prefer_gpu"]),
    }


def encode_result(targets: list[TargetSpec] | None) -> dict[str, Any]:
    """Lo elegido (`None` si se canceló) como JSON."""
    return {"targets": None if targets is None else [t.to_dict() for t in targets]}


def decode_result(data: dict[str, Any]) -> list[TargetSpec] | None:
    raw = data["targets"]
    return None if raw is None else [TargetSpec.from_dict(t) for t in raw]


def pick_video_targets(
    video_path: Path,
    shots: list[Shot],
    avatars: list[AvatarOption],
    *,
    default_mode: SwapMode = "body",
    initial_targets: list[TargetSpec] | None = None,
    models_dir: Path | None = None,
    prefer_gpu: bool = True,
) -> list[TargetSpec] | None:
    """Abre el selector de personajes en un subproceso; devuelve `TargetSpec`s o `None` si cancela.

    Igual que `video_picker.pick_video_targets`, pero sin dejar SAM 2.1 en este proceso. Ctrl+C
    en la terminal llega como `KeyboardInterrupt`, como antes; un fallo, como `PickerError`.
    """
    # Las descargas que falten, aquí y a la vista (el subproceso no enseña lo que escribe).
    ensure_models(keys=list(SAM21_MODEL_KEYS), models_dir=models_dir)
    request = encode_request(
        video_path,
        shots,
        avatars,
        default_mode=default_mode,
        initial_targets=initial_targets,
        models_dir=models_dir,
        prefer_gpu=prefer_gpu,
    )
    with tempfile.TemporaryDirectory(prefix="curituber-picker-") as tmp:
        request_path = Path(tmp) / "request.json"
        result_path = Path(tmp) / "result.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        cmd = [sys.executable, "-m", _WORKER_MODULE, str(request_path), str(result_path)]
        try:
            run_worker_process(cmd, cancel_message="Selección cancelada.")
        except TaskCancelled as exc:  # Solo pasa con Ctrl+C: se avisa igual que antes
            raise KeyboardInterrupt from exc
        except WorkerFailed as exc:
            raise PickerError(
                f"Error en el selector de personajes: {exc}", exc.details, exc.returncode
            ) from exc
        return decode_result(json.loads(result_path.read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    """Lado del subproceso: lee la petición, abre la ventana y escribe lo elegido."""
    request_path, result_path = (Path(p) for p in (argv if argv is not None else sys.argv[1:]))
    kwargs = decode_request(json.loads(request_path.read_text(encoding="utf-8")))
    from curituber.app.video_picker import pick_video_targets as pick_here  # GLFW + SAM 2.1

    picked = pick_here(**kwargs)
    result_path.write_text(json.dumps(encode_result(picked)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
