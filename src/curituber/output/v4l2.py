"""Detección de dispositivos v4l2loopback y guías listas para OBS en Wayland / Niri."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform

DEFAULT_VCAM_LABEL = "Curituber"
DEFAULT_VCAM_NR = 10

V4L2_MODPROBE_CMD = (
    f"sudo modprobe v4l2loopback devices=1 video_nr={DEFAULT_VCAM_NR} "
    f'card_label="{DEFAULT_VCAM_LABEL}" exclusive_caps=1 max_buffers=2'
)

V4L2_PERSIST_SNIPPET = f"""# /etc/modules-load.d/curituber-v4l2loopback.conf
v4l2loopback

# /etc/modprobe.d/curituber-v4l2loopback.conf
options v4l2loopback devices=1 video_nr={DEFAULT_VCAM_NR} card_label="{DEFAULT_VCAM_LABEL}" exclusive_caps=1 max_buffers=2
"""

NIRI_OBS_KDL_SNIPPET = """// Añadir a ~/.config/niri/config.kdl para capturar Curituber en OBS con transparencia
window-rule {
    match app-id="^curituber$"
    open-floating true
    default-column-width { fixed 960; }
    default-window-height { fixed 720; }
    draw-border-with-background false
    border { off; }
    shadow { off; }
}
"""


def kernel_modules_missing(
    *,
    release: str | None = None,
    module_roots: tuple[Path, ...] = (Path("/usr/lib/modules"), Path("/lib/modules")),
) -> bool:
    """True si no están los módulos del kernel en uso: se actualizó el kernel sin reiniciar.

    Al actualizar el kernel, el gestor de paquetes borra la carpeta de módulos del que sigue en
    marcha; `modprobe` ya no encuentra ninguno (tampoco v4l2loopback) hasta reiniciar.
    """
    rel = release or platform.release()
    roots = [root for root in module_roots if root.is_dir()]
    return bool(roots) and not any((root / rel).is_dir() for root in roots)


def kernel_reboot_hint(release: str | None = None) -> str:
    """Explicación para el usuario cuando falta reiniciar tras actualizar el kernel."""
    rel = release or platform.release()
    return (
        f"El kernel se actualizó y el que está en uso ({rel}) ya no tiene sus módulos, así que "
        "`modprobe` no puede cargar v4l2loopback. Reinicia el equipo y vuelve a ejecutar:\n"
        f"  {V4L2_MODPROBE_CMD}"
    )


@dataclass(frozen=True)
class V4L2LoopbackStatus:
    """Estado actual del módulo v4l2loopback y dispositivos virtuales disponibles."""

    module_loaded: bool
    devices: tuple[tuple[str, str], ...]  # ((ruta "/dev/video10", etiqueta), ...)
    recommended_device: str | None
    modprobe_command: str = V4L2_MODPROBE_CMD

    @property
    def ready(self) -> bool:
        return self.recommended_device is not None


def _is_virtual_v4l2_entry(entry: Path) -> bool:
    """Comprueba en sysfs si una entrada videoN corresponde a un dispositivo virtual (loopback)."""
    try:
        resolved = str(entry.resolve())
    except OSError:
        resolved = str(entry)
    if "/devices/virtual/" in resolved:
        return True
    # En pruebas o kernels sin symlink virtual, un dispositivo físico tiene `device/driver` no loopback.
    dev_link = entry / "device"
    if not dev_link.exists():
        return True
    try:
        driver = (dev_link / "driver").resolve().name.lower()
    except OSError:
        return False
    return "loopback" in driver


def _priority_key(item: tuple[str, str]) -> tuple[int, str]:
    """Orden de preferencia: la cámara 'Curituber', luego otras virtuales u OBS."""
    dev_path, label = item
    low = label.lower()
    if "curituber" in low:
        return (0, dev_path)
    if "virtual" in low or "obs" in low or "loopback" in low:
        return (1, dev_path)
    return (2, dev_path)


def detect_v4l2loopback(
    *,
    sys_video_dir: Path = Path("/sys/class/video4linux"),
    sys_module_dir: Path = Path("/sys/module/v4l2loopback"),
    dev_dir: Path = Path("/dev"),
) -> V4L2LoopbackStatus:
    """Detecta sin subprocesos si v4l2loopback está cargado y qué `/dev/video*` virtuales existen."""
    module_loaded = sys_module_dir.is_dir()
    found: list[tuple[str, str]] = []

    if sys_video_dir.is_dir():
        for entry in sorted(sys_video_dir.glob("video*")):
            if not _is_virtual_v4l2_entry(entry):
                continue
            dev_node = dev_dir / entry.name
            if not dev_node.exists():
                continue
            name_file = entry / "name"
            try:
                label = name_file.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                label = entry.name
            found.append((str(dev_node), label or entry.name))

    found.sort(key=_priority_key)
    devices = tuple(found)
    return V4L2LoopbackStatus(
        module_loaded=module_loaded or bool(devices),
        devices=devices,
        recommended_device=devices[0][0] if devices else None,
    )
