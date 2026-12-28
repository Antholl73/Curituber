"""Gestor de descarga y verificación de modelos ligeros para Curituber."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile


@dataclass(frozen=True)
class ModelSpec:
    """Especificación de un modelo descargable localmente."""

    key: str
    filename: str
    url: str
    group: str
    description: str
    archive_member: str | None = None  # Sufijo del archivo a extraer cuando `url` es un .zip
    sha256: str | None = None  # Huella del archivo final (opcional)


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
    "pose_art": ModelSpec(
        key="pose_art",
        filename="rtmpose-m_humanart_256x192.onnx",
        url=(
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
            "rtmpose-m_8xb256-420e_humanart-256x192-8430627b_20230611.zip"
        ),
        group="oneshot",
        description="RTMPose-m Human-Art ONNX (pose 2D en dibujos y fotos, one-shot)",
        archive_member="end2end.onnx",
        sha256="12e1b9fcbcd867c3fb6d8f4d509cf1d8c5373df5e529676e32f6dd888758316c",
    ),
    "sam21_vision": ModelSpec(
        key="sam21_vision",
        filename="sam21_tiny/vision_encoder.onnx",
        url=(
            "https://huggingface.co/square-zero-labs/"
            "sam2.1-tiny-video-onnx/resolve/main/onnx/vision_encoder.onnx"
        ),
        group="video",
        description="SAM 2.1 Hiera-Tiny Vision Encoder ONNX (segmentación de video)",
    ),
    "sam21_decoder": ModelSpec(
        key="sam21_decoder",
        filename="sam21_tiny/mask_decoder.onnx",
        url=(
            "https://huggingface.co/square-zero-labs/"
            "sam2.1-tiny-video-onnx/resolve/main/onnx/mask_decoder.onnx"
        ),
        group="video",
        description="SAM 2.1 Hiera-Tiny Mask Decoder ONNX (clics y máscaras)",
    ),
    "sam21_mem_enc": ModelSpec(
        key="sam21_mem_enc",
        filename="sam21_tiny/memory_encoder.onnx",
        url=(
            "https://huggingface.co/square-zero-labs/"
            "sam2.1-tiny-video-onnx/resolve/main/onnx/memory_encoder.onnx"
        ),
        group="video",
        description="SAM 2.1 Hiera-Tiny Memory Encoder ONNX (memoria temporal)",
    ),
    "sam21_mem_attn": ModelSpec(
        key="sam21_mem_attn",
        filename="sam21_tiny/memory_attention.onnx",
        url=(
            "https://huggingface.co/square-zero-labs/"
            "sam2.1-tiny-video-onnx/resolve/main/onnx/memory_attention.onnx"
        ),
        group="video",
        description="SAM 2.1 Hiera-Tiny Memory Attention ONNX (seguimiento en video)",
    ),
    "sam21_ptr_tpos": ModelSpec(
        key="sam21_ptr_tpos",
        filename="sam21_tiny/pointer_tpos.onnx",
        url=(
            "https://huggingface.co/square-zero-labs/"
            "sam2.1-tiny-video-onnx/resolve/main/onnx/pointer_tpos.onnx"
        ),
        group="video",
        description="SAM 2.1 Hiera-Tiny Pointer Temporal Pos ONNX",
    ),
    "sam21_const": ModelSpec(
        key="sam21_const",
        filename="sam21_tiny/constants.json",
        url=(
            "https://huggingface.co/square-zero-labs/"
            "sam2.1-tiny-video-onnx/resolve/main/constants.json"
        ),
        group="video",
        description="SAM 2.1 Hiera-Tiny constantes temporales de memoria",
    ),
    "lama": ModelSpec(
        key="lama",
        filename="lama_fp32.onnx",
        url="https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        group="video",
        description="LaMa Inpainting FP32 ONNX (borrado de personaje manteniendo el fondo)",
    ),
}

SAM21_MODEL_KEYS: tuple[str, ...] = (
    "sam21_vision",
    "sam21_decoder",
    "sam21_mem_enc",
    "sam21_mem_attn",
    "sam21_ptr_tpos",
    "sam21_const",
)

VIDEO_MODEL_KEYS: tuple[str, ...] = (*SAM21_MODEL_KEYS, "lama")


def keys_for_group(group: str) -> list[str]:
    """Devuelve las claves de `MODEL_SPECS` pertenecientes a un grupo (`tracking`, `oneshot`, `video`)."""
    return [k for k, spec in MODEL_SPECS.items() if spec.group == group]


def missing_model_keys(
    keys: list[str] | tuple[str, ...] | None = None,
    models_dir: Path | None = None,
) -> list[str]:
    """Devuelve las claves solicitadas cuyo archivo aún no existe (o está vacío) en `models/`."""
    target_dir = get_models_dir(models_dir)
    selected = list(MODEL_SPECS.keys()) if keys is None else list(keys)
    missing: list[str] = []
    for key in selected:
        spec = MODEL_SPECS[key]
        path = target_dir / spec.filename
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(key)
    return missing


def get_models_dir(models_dir: Path | None = None) -> Path:
    """Devuelve la ruta de la carpeta de modelos locales."""
    if models_dir is not None:
        return models_dir
    env_dir = os.environ.get("CURITUBER_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[3] / "models"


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


def _extract_member(archive: Path, member_suffix: str, dest: Path) -> None:
    """Extrae de un .zip solo el archivo pedido, sin escribir ninguna otra ruta del paquete."""
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with zipfile.ZipFile(archive) as zf:
        name = next((n for n in zf.namelist() if n.endswith(member_suffix)), None)
        if name is None:
            raise ValueError(f"{archive.name} no contiene {member_suffix}")
        with zf.open(name) as src, tmp_path.open("wb") as out:
            shutil.copyfileobj(src, out)
    tmp_path.replace(dest)


def _check_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        path.unlink()
        raise ValueError(f"{path.name}: huella SHA-256 inesperada; se descartó la descarga")


def fetch_model(spec: ModelSpec, dest: Path) -> Path:
    """Descarga un modelo y, si viene comprimido, deja solo el archivo necesario."""
    if spec.archive_member is None:
        download_file(spec.url, dest)
    else:
        archive = dest.with_suffix(".zip")
        try:
            download_file(spec.url, archive)
            _extract_member(archive, spec.archive_member, dest)
        finally:
            archive.unlink(missing_ok=True)
    if spec.sha256 is not None:
        _check_sha256(dest, spec.sha256)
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
            fetch_model(spec, path)
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[curituber] Listo: {path.name} ({size_mb:.1f} MB)")
        else:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[curituber] Ya existe: {path.name} ({size_mb:.1f} MB)")
        resolved[key] = path

    return resolved
