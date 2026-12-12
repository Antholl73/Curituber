"""Capa de salida multiplataforma: cámara virtual y guías OBS para Linux, Windows y macOS."""

from curituber.output.platform_setup import (
    HYPRLAND_OBS_SNIPPET,
    LINUX_INSTALL_CMDS,
    PlatformInfo,
    StreamingGuide,
    build_streaming_guide,
    detect_platform,
)
from curituber.output.v4l2 import (
    DEFAULT_VCAM_LABEL,
    DEFAULT_VCAM_NR,
    NIRI_OBS_KDL_SNIPPET,
    V4L2_MODPROBE_CMD,
    V4L2_PERSIST_SNIPPET,
    V4L2LoopbackStatus,
    detect_v4l2loopback,
)
from curituber.output.virtual_cam import (
    VCAM_BG_COLORS,
    VCAM_BG_ORDER,
    OffscreenFrameReader,
    VirtualCamConfig,
    VirtualCamSink,
)

__all__ = [
    "DEFAULT_VCAM_LABEL",
    "DEFAULT_VCAM_NR",
    "HYPRLAND_OBS_SNIPPET",
    "LINUX_INSTALL_CMDS",
    "NIRI_OBS_KDL_SNIPPET",
    "OffscreenFrameReader",
    "PlatformInfo",
    "StreamingGuide",
    "V4L2LoopbackStatus",
    "V4L2_MODPROBE_CMD",
    "V4L2_PERSIST_SNIPPET",
    "VCAM_BG_COLORS",
    "VCAM_BG_ORDER",
    "VirtualCamConfig",
    "VirtualCamSink",
    "build_streaming_guide",
    "detect_platform",
    "detect_v4l2loopback",
]
