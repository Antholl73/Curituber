"""Gestor de descarga y verificación de modelos ligeros para Curituber."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import urllib.request


@dataclass(frozen=True)
class ModelSpec:
    """Especificación de un modelo descargable localmente."""

    key: str
    filename: str
    url: str
    group: str
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "pose_lite": ModelSpec(
        key="pose_lite",
        filename="pose_landmarker_lite.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        ),
        group="tracking",
        description="MediaPipe Pose Landmarker Lite (33 puntos 3D, tiempo real)",
    ),
    "pose_full": ModelSpec(
        key="pose_full",
        filename="pose_landmarker_full.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        ),
        group="tracking",
        description="MediaPipe Pose Landmarker Full (mayor precisión para baile)",
    ),
    "face": ModelSpec(
        key="face",
        filename="face_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
        ),
        group="tracking",
        description="MediaPipe Face Landmarker (478 puntos + blendshapes)",
    ),
    "hand": ModelSpec(
        key="hand",
        filename="hand_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        ),
        group="tracking",
        description="MediaPipe Hand Landmarker (21 puntos 3D por mano)",
    ),
    "depth_small": ModelSpec(
        key="depth_small",
        filename="depth_anything_v2_vits.onnx",
        url=(
            "https://huggingface.co/onnx-community/"
            "depth-anything-v2-small/resolve/main/onnx/model.onnx"
        ),
        group="oneshot",
        description="Depth Anything V2 Small ONNX (relieve 3D one-shot)",
    ),
    "isnet": ModelSpec(
        key="isnet",
        filename="isnet-general-use.onnx",
        url=(
            "https://huggingface.co/x-Liola-x/isnet-general-use-onnx/"
            "resolve/892a1bf4b12e74aa38a5e0d5e1e28ab9748beaed/isnet-general-use.onnx"
        ),
        group="oneshot",
        description="IS-Net General Use ONNX (recorte de fondo one-shot)",
    ),
}


def get_models_dir(models_dir: Path | None = None) -> Path:
    """Devuelve la ruta de la carpeta de modelos locales."""
    if models_dir is not None:
        return models_dir
    env_dir = os.environ.get("CURITUBER_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "models"


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 256) -> Path:
    """Descarga un archivo a disco de forma atómica usando un archivo temporal."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Curituber/0.1 (+https://github.com)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response, tmp_path.open("wb") as out:
            while chunk := response.read(chunk_size):
                out.write(chunk)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dest


def ensure_models(
    keys: list[str] | None = None,
    models_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Asegura que los modelos solicitados estén presentes en disco."""
    target_dir = get_models_dir(models_dir)
    selected = list(MODEL_SPECS.keys()) if keys is None else keys
    resolved: dict[str, Path] = {}

    for key in selected:
        if key not in MODEL_SPECS:
            raise KeyError(f"Modelo desconocido: {key}")
        spec = MODEL_SPECS[key]
        path = target_dir / spec.filename
        if force or not path.exists() or path.stat().st_size == 0:
            print(f"[curituber] Descargando {spec.key} ({spec.filename})...")
            download_file(spec.url, path)
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[curituber] Listo: {path.name} ({size_mb:.1f} MB)")
        else:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[curituber] Ya existe: {path.name} ({size_mb:.1f} MB)")
        resolved[key] = path

    return resolved
