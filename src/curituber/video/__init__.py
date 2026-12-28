"""Paquete ligero para reemplazo offline de personajes en video (Modo Curis).

Solo reexporta contratos y el orquestador (`pipeline.py`), nunca módulos con ONNX ni OpenGL.
"""

from curituber.video.contracts import (
    CharacterTrack,
    PointPrompt,
    Shot,
    SwapMode,
    TargetSpec,
    VideoMeta,
    VideoSwapConfig,
    VideoSwapResult,
)
from curituber.video.pipeline import analyze_video_shots, swap_video

__all__ = [
    "CharacterTrack",
    "PointPrompt",
    "Shot",
    "SwapMode",
    "TargetSpec",
    "VideoMeta",
    "VideoSwapConfig",
    "VideoSwapResult",
    "analyze_video_shots",
    "swap_video",
]
