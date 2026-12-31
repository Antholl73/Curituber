"""Detección de plataforma y guías de streaming / OBS para Linux, Windows y macOS."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import sys

from curituber.output.v4l2 import (
    NIRI_OBS_KDL_SNIPPET,
    V4L2_MODPROBE_CMD,
    V4L2_PERSIST_SNIPPET,
    detect_v4l2loopback,
    kernel_modules_missing,
)

HYPRLAND_OBS_SNIPPET = """# Añadir a ~/.config/hypr/hyprland.conf para capturar Curituber en OBS
windowrulev2 = float, class:^(curituber)$
windowrulev2 = noborder, class:^(curituber)$
windowrulev2 = noshadow, class:^(curituber)$
windowrulev2 = size 960 720, class:^(curituber)$
"""

LINUX_INSTALL_CMDS: dict[str, str] = {
    "arch": "sudo pacman -S v4l2loopback-dkms",
    "debian": "sudo apt install v4l2loopback-dkms",
    "fedora": "sudo dnf install v4l2loopback",
}


@dataclass(frozen=True)
class PlatformInfo:
    """Resumen ligero del sistema operativo y entorno gráfico actual."""

    os_key: str  # "linux" | "windows" | "macos"
    os_label: str
    distro_id: str = ""
    distro_family: str = ""  # "arch" | "debian" | "fedora" | ""
    desktop: str = ""
    display_server: str = ""


@dataclass(frozen=True)
class StreamingGuide:
    """Guía de cámara virtual y OBS adaptada a un sistema operativo."""

    os_key: str
    title: str
    vcam_backend: str
    ready: bool | None  # True/False si es verificable (Linux), None si depende de OBS (Win/Mac)
    status_lines: tuple[str, ...]
    obs_lines: tuple[str, ...]
    copy_actions: tuple[tuple[str, str], ...]  # ((etiqueta, contenido_a_copiar), ...)


def _read_os_release(path: Path) -> dict[str, str]:
    """Lee `/etc/os-release` como diccionario (vacío si no existe)."""
    info: dict[str, str] = {}
    if not path.is_file():
        return info
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" not in line or line.lstrip().startswith("#"):
                continue
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        return {}
    return info


def _distro_family(distro_id: str, id_like: str) -> str:
    """Familia de la distro (arch, debian, fedora) para el comando de instalación."""
    tokens = f"{distro_id} {id_like}".lower().split()
    if any(t in ("arch", "cachyos", "endeavouros", "manjaro", "garuda") for t in tokens):
        return "arch"
    if any(t in ("debian", "ubuntu", "linuxmint", "pop", "elementary", "kali") for t in tokens):
        return "debian"
    if any(t in ("fedora", "rhel", "centos", "nobara", "bazzite", "opensuse") for t in tokens):
        return "fedora"
    return ""


def detect_platform(
    *,
    platform_str: str | None = None,
    env: Mapping[str, str] | None = None,
    os_release_path: Path = Path("/etc/os-release"),
) -> PlatformInfo:
    """Detecta Linux (distro + Wayland/X11/compositor), Windows o macOS sin subprocesos."""
    plat = (platform_str or sys.platform).lower()
    environ = env if env is not None else os.environ

    if plat.startswith("win"):
        return PlatformInfo(os_key="windows", os_label="Windows", display_server="windows")
    if plat == "darwin":
        return PlatformInfo(os_key="macos", os_label="macOS", display_server="macos")

    rel = _read_os_release(os_release_path)
    distro_id = rel.get("ID", "").lower()
    pretty = rel.get("NAME") or rel.get("PRETTY_NAME") or "Linux"
    family = _distro_family(distro_id, rel.get("ID_LIKE", ""))

    is_wayland = (
        bool(environ.get("WAYLAND_DISPLAY"))
        or environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )
    disp = "wayland" if is_wayland else "x11"
    raw_desk = (environ.get("XDG_CURRENT_DESKTOP") or environ.get("DESKTOP_SESSION") or "").lower()
    if environ.get("NIRI_SOCKET") or "niri" in raw_desk:
        desktop = "niri"
    elif environ.get("HYPRLAND_INSTANCE_SIGNATURE") or "hyprland" in raw_desk:
        desktop = "hyprland"
    elif "kde" in raw_desk or "plasma" in raw_desk:
        desktop = "kde"
    elif "gnome" in raw_desk:
        desktop = "gnome"
    else:
        desktop = raw_desk.split(":")[0] if raw_desk else ""

    session_tag = f"{disp.capitalize()}/{desktop.capitalize()}" if desktop else disp.upper()
    return PlatformInfo(
        os_key="linux",
        os_label=f"Linux · {pretty} ({session_tag})",
        distro_id=distro_id,
        distro_family=family,
        desktop=desktop,
        display_server=disp,
    )


def build_streaming_guide(
    target_os: str | None = None,
    *,
    platform_info: PlatformInfo | None = None,
) -> StreamingGuide:
    """Genera instrucciones prácticas de cámara virtual y OBS para Linux, Windows o macOS."""
    info = platform_info or detect_platform()
    os_key = (target_os or info.os_key).lower()

    if os_key == "windows":
        return StreamingGuide(
            os_key="windows",
            title="Streaming · Windows (OBS Virtual Camera y OBS Studio)",
            vcam_backend="OBS Virtual Camera / Unity Capture",
            ready=None,
            status_lines=(
                "Cámara virtual: usa el driver de OBS Virtual Camera (incluido con OBS Studio).",
                "1) Instala OBS Studio (o Unity Capture) una sola vez.",
                "2) En Curituber activa «Cámara virtual» y elige «Fondo VCam: verde» (chroma) u «oscuro».",
                "3) En Discord, Meet o Zoom selecciona 'OBS Virtual Camera'.",
            ),
            obs_lines=(
                "OBS con transparencia real (sin pantalla verde):",
                "1) En Curituber pon «Fondo ventana: transparente» y «Sin bordes: sí».",
                "2) En OBS agrega 'Captura de ventana' (método Windows 10/11) → ventana 'Curituber'.",
                "3) Marca 'Permitir transparencia' en las propiedades de la captura.",
            ),
            copy_actions=(
                (
                    "Comando CLI (Windows + cámara virtual)",
                    "curituber avatar --virtual-cam --framing stream --vcam-bg green",
                ),
                (
                    "Comando CLI (Windows + OBS transparente)",
                    "curituber avatar --bg transparent --borderless --framing stream",
                ),
            ),
        )

    if os_key == "macos":
        return StreamingGuide(
            os_key="macos",
            title="Streaming · macOS (OBS Virtual Camera y OBS Studio)",
            vcam_backend="OBS Virtual Camera",
            ready=None,
            status_lines=(
                "Cámara virtual: usa OBS Virtual Camera (incluido en OBS Studio para macOS).",
                "1) Instala OBS Studio y ábrelo una vez para registrar la extensión de cámara.",
                "2) Concede permiso de cámara a la terminal en Ajustes → Privacidad → Cámara.",
                "3) Activa 'Cámara virtual' en Curituber y elige 'OBS Virtual Camera' en tus apps.",
            ),
            obs_lines=(
                "OBS con transparencia real (sin pantalla verde):",
                "1) En Curituber pon «Fondo ventana: transparente» y «Sin bordes: sí».",
                "2) En OBS agrega 'Captura de pantalla de macOS' → método 'Captura de ventana' → 'Curituber'.",
            ),
            copy_actions=(
                (
                    "Comando CLI (macOS + cámara virtual)",
                    "curituber avatar --virtual-cam --framing stream --vcam-bg green",
                ),
                (
                    "Comando CLI (macOS + OBS transparente)",
                    "curituber avatar --bg transparent --borderless --framing stream",
                ),
            ),
        )

    # Linux (multi-distro: Arch/CachyOS, Ubuntu/Debian, Fedora; Wayland y X11)
    st = detect_v4l2loopback() if info.os_key == "linux" else None
    install_cmd = LINUX_INSTALL_CMDS.get(
        info.distro_family,
        "Arch/CachyOS: sudo pacman -S v4l2loopback-dkms | Debian/Ubuntu: sudo apt install v4l2loopback-dkms | Fedora: sudo dnf install v4l2loopback",
    )
    if st is not None and st.ready:
        status_lines = (
            f"✓ v4l2loopback listo → {st.recommended_device}",
            *(f"  • {dev} ({label})" for dev, label in st.devices),
            "En Discord, Meet o OBS elige la cámara 'Curituber' (fondo verde para chroma).",
        )
        ready: bool | None = True
    elif info.os_key == "linux" and kernel_modules_missing():
        status_lines = (
            "! v4l2loopback no está cargado y `modprobe` fallará hasta reiniciar:",
            (
                f"  el kernel se actualizó y el que está en uso ({platform.release()})"
                " ya no tiene sus módulos."
            ),
            "1) Reinicia el equipo.",
            f"2) Activa: {V4L2_MODPROBE_CMD}",
        )
        ready = False
    else:
        status_lines = (
            "! v4l2loopback no está cargado en esta sesión.",
            f"Instalar paquete (1 vez): {install_cmd}",
            f"Activar ahora: {V4L2_MODPROBE_CMD}",
        )
        ready = False

    if info.desktop == "niri":
        obs_lines = (
            "OBS con transparencia real en Niri (PipeWire):",
            "1) Pega la regla KDL en ~/.config/niri/config.kdl.",
            "2) En Curituber pon «Fondo ventana: transparente» y «Sin bordes: sí».",
            "3) En OBS añade 'Captura de ventana (PipeWire)' → 'Curituber'.",
        )
    elif info.desktop == "hyprland":
        obs_lines = (
            "OBS con transparencia real en Hyprland (PipeWire):",
            "1) Pega las windowrulev2 en ~/.config/hypr/hyprland.conf.",
            "2) En Curituber pon «Fondo ventana: transparente» y «Sin bordes: sí».",
            "3) En OBS añade 'Captura de ventana (PipeWire)' → 'Curituber'.",
        )
    else:
        obs_lines = (
            "OBS con transparencia real en Linux (Wayland PipeWire / X11):",
            "1) En Curituber pon «Fondo ventana: transparente» y «Sin bordes: sí».",
            "2) En OBS añade 'Captura de ventana (PipeWire)' en Wayland o 'Captura de ventana (XComposite)' en X11.",
            "3) Marca 'Permitir transparencia' / 'Swap red and blue' solo si tu compositor lo requiere.",
        )

    copy_actions: list[tuple[str, str]] = [
        ("Copiar comando `sudo modprobe v4l2loopback ...`", V4L2_MODPROBE_CMD),
        ("Copiar config persistente de v4l2loopback", V4L2_PERSIST_SNIPPET),
    ]
    if info.desktop == "hyprland":
        copy_actions.append(("Copiar regla de Hyprland para OBS", HYPRLAND_OBS_SNIPPET))
        copy_actions.append(("Copiar regla KDL de Niri para OBS", NIRI_OBS_KDL_SNIPPET))
    else:
        copy_actions.append(("Copiar regla KDL de Niri para OBS", NIRI_OBS_KDL_SNIPPET))
        copy_actions.append(("Copiar regla de Hyprland para OBS", HYPRLAND_OBS_SNIPPET))

    return StreamingGuide(
        os_key="linux",
        title=f"Streaming · {info.os_label if info.os_key == 'linux' else 'Linux (v4l2loopback y OBS)'}",
        vcam_backend="v4l2loopback",
        ready=ready,
        status_lines=status_lines,
        obs_lines=obs_lines,
        copy_actions=tuple(copy_actions),
    )
