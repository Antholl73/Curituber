"""Contratos de datos y protocolos puros para el reemplazo offline de personajes en video.

No importa ONNX Runtime, OpenCV ni ModernGL para poder cargarse desde el menú o el CLI
sin penalizar el arranque ni el presupuesto de memoria del modo en vivo.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

SwapMode = Literal["body", "head"]

# Versión de la firma de las poses: subirla invalida solo `tracks/` (no las máscaras ni el fondo).
TRACK_SIG_VERSION = 2


@dataclass(frozen=True)
class VideoMeta:
    """Metadatos básicos de un clip de entrada."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    has_audio: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "duration_s": self.duration_s,
            "has_audio": self.has_audio,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> VideoMeta:
        return cls(
            path=Path(str(data["path"])),
            width=int(data["width"]),  # type: ignore[arg-type]
            height=int(data["height"]),  # type: ignore[arg-type]
            fps=float(data["fps"]),  # type: ignore[arg-type]
            frame_count=int(data["frame_count"]),  # type: ignore[arg-type]
            duration_s=float(data["duration_s"]),  # type: ignore[arg-type]
            has_audio=bool(data.get("has_audio", False)),
        )


@dataclass(frozen=True)
class Shot:
    """Plano continuo del video en el intervalo semiabierto `[start_frame, end_frame)`."""

    index: int
    start_frame: int
    end_frame: int

    @property
    def frame_count(self) -> int:
        return max(0, self.end_frame - self.start_frame)

    def to_dict(self) -> dict[str, int]:
        return {
            "index": self.index,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Shot:
        return cls(
            index=int(data["index"]),  # type: ignore[arg-type]
            start_frame=int(data["start_frame"]),  # type: ignore[arg-type]
            end_frame=int(data["end_frame"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PointPrompt:
    """Punto de guía sobre un frame normalizado `[0..1]` para seleccionar o excluir un objetivo."""

    x: float
    y: float
    positive: bool = True

    def to_dict(self) -> dict[str, object]:
        return {"x": self.x, "y": self.y, "positive": self.positive}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PointPrompt:
        return cls(
            x=float(data["x"]),  # type: ignore[arg-type]
            y=float(data["y"]),  # type: ignore[arg-type]
            positive=bool(data.get("positive", True)),
        )


@dataclass(frozen=True)
class TargetSpec:
    """Personaje seleccionado para ser reemplazado en un plano concreto."""

    target_id: int
    shot_index: int
    avatar_glb: Path
    mode: SwapMode = "body"
    prompts: tuple[PointPrompt, ...] = ()
    init_frame: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "shot_index": self.shot_index,
            "avatar_glb": str(self.avatar_glb),
            "mode": self.mode,
            "prompts": [p.to_dict() for p in self.prompts],
            "init_frame": self.init_frame,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TargetSpec:
        raw_mode = str(data.get("mode", "body"))
        mode: SwapMode = "head" if raw_mode == "head" else "body"
        raw_prompts = data.get("prompts") or ()
        prompts = tuple(
            PointPrompt.from_dict(p)  # type: ignore[arg-type]
            for p in raw_prompts  # type: ignore[union-attr]
        )
        raw_init = data.get("init_frame")
        return cls(
            target_id=int(data["target_id"]),  # type: ignore[arg-type]
            shot_index=int(data["shot_index"]),  # type: ignore[arg-type]
            avatar_glb=Path(str(data["avatar_glb"])),
            mode=mode,
            prompts=prompts,
            init_frame=int(raw_init) if raw_init is not None else None,  # type: ignore[arg-type]
        )


def _short_hash(payload: object) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def prompts_signature(target: TargetSpec, shot: Shot) -> str:
    """Huella estable de los clics y frame inicial de un objetivo (valida el caché de máscaras).

    Vive aquí (sin ONNX) para que el proceso principal y los subprocesos calculen siempre la
    misma firma: si divergieran, las máscaras se recalcularían en cada ejecución.
    """
    payload = {
        "shot": [shot.index, shot.start_frame, shot.end_frame],
        "init_frame": target.init_frame,
        "prompts": [[round(p.x, 4), round(p.y, 4), bool(p.positive)] for p in target.prompts],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def mask_signature(prompts_sig: str, stride: int) -> str:
    """Identidad del contenido de una máscara: clics + paso real de SAM 2.1 con que se calculó."""
    return _short_hash(["mask", prompts_sig, int(stride)])


def track_signature(
    target: TargetSpec,
    shot: Shot,
    *,
    mask_sig: str | None,
    audio_lipsync: bool,
) -> str:
    """Firma de una pose cacheada: plano exacto, máscara usada y si lleva boca por audio."""
    return _short_hash(
        {
            "v": TRACK_SIG_VERSION,
            "shot": [shot.index, shot.start_frame, shot.end_frame],
            "mask": mask_sig,
            "lipsync": bool(audio_lipsync),
        }
    )


def clean_bg_signature(mask_sigs: Sequence[str], inpaint_stride: int) -> str:
    """Firma del fondo limpio de un plano: máscaras `body` borradas + paso pedido de LaMa."""
    return _short_hash(["clean_bg", list(mask_sigs), int(inpaint_stride)])


def occlusion_signature(entries: Sequence[tuple[int, str, str]], occlusion_stride: int) -> str:
    """Firma de las oclusiones de un plano: `(target_id, modo, firma_máscara)` + paso pedido."""
    return _short_hash(
        ["occlusion", [[int(t), str(m), str(s)] for t, m, s in entries], int(occlusion_stride)]
    )


def clip_shots(shots: Sequence[Shot], limit: int) -> list[Shot]:
    """Recorta la lista de planos a `[0, limit)` conservando sus índices (vista previa)."""
    out: list[Shot] = []
    for s in shots:
        if s.start_frame >= limit:
            break
        out.append(Shot(index=s.index, start_frame=s.start_frame, end_frame=min(s.end_frame, limit)))
    return out


@dataclass(frozen=True)
class ProgressEvent:
    """Avance de una fase del pipeline de video para barras de progreso y ETA."""

    phase_index: int  # 1..phase_count
    phase_count: int
    phase_key: str  # "scenes", "segment", "inpaint", "pose", "occlusion", "render"
    label: str  # Texto corto para el usuario (p. ej. "Máscaras SAM 2.1")
    done: int
    total: int

    @property
    def fraction(self) -> float:
        return 0.0 if self.total <= 0 else max(0.0, min(1.0, self.done / self.total))


class VideoCancelled(RuntimeError):
    """El usuario canceló la generación del video (Esc o Ctrl+C)."""


@dataclass
class CharacterTrack:
    """Trayectoria 2D suavizada de un personaje (cuerpo + manos/dedos 3D) a lo largo de un plano."""

    target_id: int
    shot_index: int
    start_frame: int
    end_frame: int
    pose_2d: np.ndarray  # (N, 33, 3) float32: (x_norm, y_norm, confianza) en [0, 1]
    boxes: np.ndarray  # (N, 4) float32: (x0, y0, x1, y1) normalizados en [0, 1]
    mouth_open: np.ndarray  # (N,) float32 en [0, 1]
    valid: np.ndarray  # (N,) bool: True si el personaje aparece en ese frame
    pose_depth: np.ndarray | None = None  # (N, 33) float32: profundidad relativa al torso (+ = más cerca)
    left_hand_world: np.ndarray | None = None  # (N, 21, 3) float32
    left_hand_image: np.ndarray | None = None  # (N, 21, 2) float32
    left_hand_openness: np.ndarray | None = None  # (N,) float32 en [0, 1]
    left_hand_valid: np.ndarray | None = None  # (N,) bool
    right_hand_world: np.ndarray | None = None  # (N, 21, 3) float32
    right_hand_image: np.ndarray | None = None  # (N, 21, 2) float32
    right_hand_openness: np.ndarray | None = None  # (N,) float32 en [0, 1]
    right_hand_valid: np.ndarray | None = None  # (N,) bool

    @property
    def frame_count(self) -> int:
        return int(self.pose_2d.shape[0])


@dataclass(frozen=True)
class VideoSwapConfig:
    """Parámetros de ejecución para un trabajo de reemplazo en video."""

    mode: SwapMode = "body"
    prefer_gpu: bool = True
    use_audio_lipsync: bool = False
    detect_scenes: bool = True
    scene_threshold: float = 0.42
    max_frames: int = 0  # 0 = procesar todo el clip
    force_retrack: bool = False
    mask_stride: int = 0  # 0 = auto (1 en GPU, 6 en CPU con flujo óptico)
    inpaint_background: bool = True  # Borrar personaje(s) `body` cuando existen máscaras SAM 2.1
    inpaint_stride: int = 0  # 0 = auto (3 en GPU, 6 en CPU en cámara móvil; cámara fija=mediana)
    enable_occlusion: bool = True  # Oclusiones de primer plano con Depth Anything V2 Small
    occlusion_stride: int = 0  # 0 = auto (2 en GPU, 4 en CPU)
    tint_strength: float = 0.25
    scale_margin: float = 1.12  # Margen de cobertura (>1 cubre mejor al personaje original)
    crf: int = 20


@dataclass(frozen=True)
class VideoSwapResult:
    """Resumen devuelto al terminar la generación del video."""

    output_path: Path
    job_dir: Path
    meta: VideoMeta
    shots: tuple[Shot, ...] = field(default_factory=tuple)
    frames_rendered: int = 0
    elapsed_s: float = 0.0
    cached_tracks: bool = False


class MaskTracker(Protocol):
    """Propaga máscaras binarias de uno o varios personajes a lo largo de un plano."""

    def track_shot(
        self,
        video_path: Path,
        shot: Shot,
        targets: list[TargetSpec],
        out_dir: Path,
    ) -> dict[int, Path]: ...


class BackgroundInpainter(Protocol):
    """Rellena los huecos dejados por los personajes eliminados en un plano."""

    def inpaint_shot(
        self,
        video_path: Path,
        shot: Shot,
        mask_paths: list[Path],
        out_video: Path,
    ) -> Path: ...


class PoseExtractor(Protocol):
    """Extrae la pose 2D y la caja de un personaje en un plano."""

    def extract_track(
        self,
        video_path: Path,
        shot: Shot,
        target: TargetSpec,
        mask_path: Path | None = None,
    ) -> CharacterTrack: ...
