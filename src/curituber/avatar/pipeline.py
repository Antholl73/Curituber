"""Orquestador One-Shot: caché de avatares y subproceso que los construye.

Este módulo sí se carga al transmitir, así que no importa ONNX ni los módulos que construyen
la malla: eso vive en `builder.py` y solo existe dentro del subproceso efímero.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import tempfile
import threading
import time

from curituber.assets.mannequin import get_cache_dir
from curituber.avatar.glb_writer import (
    finger_counts_from_info,
    has_mouth_from_info,
    read_glb_info,
)
from curituber.avatar.pose_points import (
    FACE_EDITABLE_POINTS,
    SIZE_SUFFIX,
    ManualPoints,
    load_points,
    points_path,
    save_points,
)
from curituber.core.tasks import (
    ProgressEvent,
    TaskCancelled,
    WorkerFailed,
    run_worker_process,
)

PIPELINE_VERSION = "oneshot-v32"

# Fases de la importación en el orden en que `builder.convert_image` las avisa.
IMPORT_STAGES: tuple[tuple[str, str], ...] = (
    ("vision", "Recorte, profundidad y pose"),
    ("face", "Proporciones y cara"),
    ("mesh", "Malla 3D y texturas"),
    ("save", "Revisión y guardado"),
)


@dataclass(frozen=True)
class AvatarBuildResult:
    """Resumen del avatar 3D generado o recuperado de caché."""

    glb_path: Path
    cached: bool
    elapsed_s: float
    vertex_count: int
    triangle_count: int
    is_full_body: bool
    pose_detected: bool
    view_count: int = 1  # Vistas del personaje que había en la imagen
    finger_counts: tuple[int, int] = (0, 0)
    has_mouth: bool = True
    notes: tuple[str, ...] = ()


def compute_avatar_cache_path(
    image_path: Path,
    cache_dir: Path | None = None,
    *,
    grid_height: int = 160,
    max_tex_dim: int = 896,
    force_matting: bool = False,
) -> Path:
    """Calcula ruta determinista en caché según el contenido binario de la imagen."""
    h = hashlib.sha256()
    h.update(PIPELINE_VERSION.encode())
    h.update(f":{grid_height}:{max_tex_dim}:{int(force_matting)}:".encode())
    with image_path.open("rb") as f:
        while chunk := f.read(1024 * 256):
            h.update(chunk)
    manual = points_path(image_path, cache_dir)
    if manual.exists():
        h.update(manual.read_bytes())
    digest = h.hexdigest()[:12]
    stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in image_path.stem)[:32]
    root = get_cache_dir(cache_dir) / "avatars"
    return root / f"{stem or 'avatar'}_{digest}.glb"


def _describe(glb_path: Path, started: float, *, cached: bool) -> AvatarBuildResult:
    """Lee del propio .glb cómo quedó el avatar, sea recién hecho o de caché."""
    info = read_glb_info(glb_path)
    return AvatarBuildResult(
        glb_path=glb_path,
        cached=cached,
        elapsed_s=time.perf_counter() - started,
        vertex_count=int(info.get("vertices", 0)),
        triangle_count=int(info.get("triangles", 0)),
        is_full_body=bool(info.get("full_body", False)),
        pose_detected=bool(info.get("pose", False)),
        view_count=int(info.get("views", 1)),
        finger_counts=finger_counts_from_info(info),
        has_mouth=has_mouth_from_info(info),
        notes=tuple(info.get("notes", ())),
    )


class ImporterError(WorkerFailed):
    """Falló el subproceso de importación; `details` guarda toda su salida (con la traza)."""


class ImportCancelled(TaskCancelled):
    """El usuario canceló la importación (Esc dos veces o Ctrl+C)."""


def _run_worker(
    cmd: list[str],
    *,
    on_progress: Callable[[int, int], None] | None = None,
    on_idle: Callable[[], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Ejecuta el importador en un subproceso (sin la terminal como entrada)."""
    try:
        run_worker_process(
            cmd,
            on_progress=on_progress,
            on_idle=on_idle,
            cancel_event=cancel_event,
            cancel_message="Importación cancelada.",
        )
    except TaskCancelled as exc:
        raise ImportCancelled(str(exc)) from exc.__cause__
    except WorkerFailed as exc:
        raise ImporterError(f"Error en el importador: {exc}", exc.details, exc.returncode) from exc


class _StageReporter:
    """Traduce el número de fase del importador a `ProgressEvent` y refresca el reloj."""

    def __init__(self, callback: Callable[[ProgressEvent], None]) -> None:
        self._callback = callback
        self._last: ProgressEvent | None = None

    def stage(self, index: int, _total: int = len(IMPORT_STAGES)) -> None:
        n = len(IMPORT_STAGES)
        if index >= n:  # Terminado: quien muestra el progreso cierra la última fase
            self._last = None
            return
        key, label = IMPORT_STAGES[max(0, index)]
        self._last = ProgressEvent(max(0, index) + 1, n, key, label, 0, 0)
        self._callback(self._last)

    def idle(self) -> None:
        if self._last is not None and self._last.indeterminate:
            self._callback(self._last)


def build_or_load_avatar(
    image_path: Path,
    *,
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    auto_download: bool = True,
    force: bool = False,
    force_matting: bool = False,
    prefer_gpu: bool = True,
    grid_height: int = 160,
    max_tex_dim: int = 896,
    isolate_process: bool = True,
    on_progress: Callable[[ProgressEvent], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> AvatarBuildResult:
    """Convierte una imagen única a avatar .glb riggeado o reutiliza el archivo en caché.

    - `on_progress(ProgressEvent)`: fase en curso (`IMPORT_STAGES`); sin % dentro de cada fase.
    - `cancel_event` o Ctrl+C cortan el subproceso y lanzan `ImportCancelled` (el .glb se
      escribe de forma atómica: nunca queda uno a medias en el caché).
    """
    t0 = time.perf_counter()
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"No se encontró la imagen de referencia: {src}")

    target_glb = (
        Path(output_path)
        if output_path is not None
        else compute_avatar_cache_path(
            src,
            cache_dir,
            grid_height=grid_height,
            max_tex_dim=max_tex_dim,
            force_matting=force_matting,
        )
    )
    # Un destino elegido a mano no es caché: puede contener el avatar de otra imagen.
    if output_path is None and not force and target_glb.exists():
        return _describe(target_glb, t0, cached=True)

    reporter = _StageReporter(on_progress) if on_progress is not None else None
    if isolate_process:
        cmd = [
            sys.executable,
            "-m",
            "curituber.avatar._worker",
            str(src),
            "--out",
            str(target_glb),
            "--grid-height",
            str(grid_height),
            "--tex-size",
            str(max_tex_dim),
        ]
        if cache_dir is not None:
            cmd.extend(["--cache-dir", str(cache_dir)])
        if models_dir is not None:
            cmd.extend(["--models-dir", str(models_dir)])
        if not auto_download:
            cmd.append("--no-download")
        if force:
            cmd.append("--force")
        if force_matting:
            cmd.append("--force-matting")
        if not prefer_gpu:
            cmd.append("--cpu-only")
        if reporter is not None:
            cmd.append("--progress")
            reporter.stage(0)  # Arrancar Python y cargar modelos ya cuenta como primera fase
        try:
            _run_worker(
                cmd,
                on_progress=reporter.stage if reporter is not None else None,
                on_idle=reporter.idle if reporter is not None else None,
                cancel_event=cancel_event,
            )
        except ImportCancelled:
            target_glb.with_suffix(".glb.part").unlink(missing_ok=True)
            raise
        return _describe(target_glb, t0, cached=False)

    from curituber.avatar.builder import convert_image  # Carga ONNX: solo aquí

    convert_image(
        src,
        target_glb,
        manual_points=load_points(points_path(src, cache_dir)),
        models_dir=models_dir,
        auto_download=auto_download,
        force_matting=force_matting,
        prefer_gpu=prefer_gpu,
        grid_height=grid_height,
        max_tex_dim=max_tex_dim,
        on_stage=reporter.stage if reporter is not None else None,
    )
    return _describe(target_glb, t0, cached=False)


def _detect_points(
    image_path: Path, *, models_dir: Path | None, isolate_process: bool
) -> ManualPoints:
    """Puntos que detecta la IA en la imagen (cuerpo, manos, ojos y boca)."""
    if isolate_process:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "points.json"
            cmd = [sys.executable, "-m", "curituber.avatar._worker", str(image_path)]
            cmd += ["--out", str(out), "--points-only"]
            if models_dir is not None:
                cmd += ["--models-dir", str(models_dir)]
            _run_worker(cmd)
            return load_points(out) or {}
    from curituber.avatar.builder import find_points

    return find_points(image_path, models_dir=models_dir)


def _face_is_complete(points: ManualPoints) -> bool:
    """Cada rasgo de la cara está decidido y, si existe, trae su tamaño."""
    return all(
        n in points and (points[n] is None or f"{n}{SIZE_SUFFIX}" in points)
        for n in FACE_EDITABLE_POINTS
    )


def _complete_face(saved: ManualPoints, detected: ManualPoints) -> ManualPoints:
    """Añade a los puntos guardados los rasgos de la cara (y tamaños) que aún no tienen.

    Los guardados antes de que existieran los recuadros de ojos no los traen: se proponen los
    detectados para que el editor no los muestre como "ausentes". Lo ya decidido a mano no cambia.
    """
    merged = dict(saved)
    for name in FACE_EDITABLE_POINTS:
        size_key = f"{name}{SIZE_SUFFIX}"
        if name not in merged and name in detected:
            merged[name] = detected[name]
        if merged.get(name) is not None and size_key not in merged and size_key in detected:
            merged[size_key] = detected[size_key]
    return merged


def propose_points(
    image_path: Path,
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    isolate_process: bool = True,
) -> ManualPoints:
    """Puntos guardados de la imagen o, si no hay, los que detecta RTMPose.

    Si los guardados no incluyen algún ojo o algún tamaño de recuadro (se guardaron con una
    versión anterior), esos se completan con la detección.
    """
    saved = load_points(points_path(image_path, cache_dir))
    if saved is not None and _face_is_complete(saved):
        return saved
    if saved is None:
        return _detect_points(image_path, models_dir=models_dir, isolate_process=isolate_process)
    try:
        detected = _detect_points(
            image_path, models_dir=models_dir, isolate_process=isolate_process
        )
    except (RuntimeError, OSError, ValueError):
        return saved  # Sin detección se abre el editor con lo guardado; los ojos se ponen a mano
    return _complete_face(saved, detected)


def store_points(image_path: Path, points: ManualPoints, cache_dir: Path | None = None) -> None:
    """Guarda los puntos corregidos; el avatar se regenera solo en la próxima importación."""
    save_points(points_path(image_path, cache_dir), points)
