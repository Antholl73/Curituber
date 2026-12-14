"""Base del menú de terminal: preferencias de la sesión, cabecera de estado y lanzar en vivo.

Las pantallas se reparten en dos mezclas (`menu_avatars.py` y `menu_setup.py`) que heredan de
`MenuBase`; `menu.py` las une en `TerminalMenu` con el bucle principal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from curituber.app.pasted_path import normalize_pasted_path
from curituber.app.tui import MenuItem, TerminalUI
from curituber.assets.mannequin import ensure_default_mannequin
from curituber.avatar.catalog import CachedAvatar, cache_summary, inspect_cached_avatar
from curituber.output.platform_setup import PlatformInfo, detect_platform

BG_CHOICES = ("transparent", "green", "dark")
VCAM_BG_CHOICES = ("green", "dark", "blue")
FRAMING_CHOICES = ("auto", "stream", "upper", "full")
FRAMING_LABELS = {
    "auto": "auto",
    "stream": "stream (abdomen arriba)",
    "upper": "upper (medio cuerpo)",
    "full": "full (cuerpo entero)",
}
POSE_CHOICES = ("full", "lite")
HANDS_CHOICES = ("auto", "always", "off")
OS_ORDER = ("linux", "windows", "macos")
OS_LABELS = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}


@dataclass
class MenuSettings:
    """Preferencias de sesión del menú (viven solo en memoria, sin archivos extra)."""

    active_glb: Path | None = None
    device: int | str = "auto"
    pose_model: str = "full"
    hands_mode: str = "auto"
    enable_face: bool = True
    enable_mic: bool = True
    bg_mode: str = "transparent"
    framing: str = "auto"
    show_cam: bool = True
    mirror: bool = True
    prefer_gpu: bool = True
    virtual_cam: bool = False
    vcam_bg: str = "green"
    borderless: bool = False
    headless_vcam: bool = False


def clean_user_path(raw: str) -> Path | None:
    """Limpia rutas escritas o pegadas (comillas, file://, ~, `\\ `, Unix/Win/macOS)."""
    return normalize_pasted_path(raw)


def cycle(options: tuple[str, ...], current: str, step: int = 1) -> str:
    """Siguiente valor de una lista cíclica (el anterior con `step=-1`)."""
    return options[(options.index(current) + step) % len(options)]


def kind_label(item: CachedAvatar) -> str:
    """Tipo de avatar en pocas letras: cuerpo, torso o externo (.glb ajeno)."""
    if item.is_full_body is True:
        return "cuerpo"
    if item.is_full_body is False:
        return "torso"
    return "externo"


def face_label(has_mouth: bool) -> str:
    """Estado de la boca para mostrar en pantalla."""
    return "boca" if has_mouth else "sin boca"


def find_index(items: list[MenuItem], value: str | None, fallback: int = 0) -> int:
    """Índice de la opción `value` (para dejar el cursor donde estaba)."""
    if value is None:
        return fallback
    for idx, it in enumerate(items):
        if it.selectable and it.value == value:
            return idx
    return fallback


class MenuBase:
    """Estado compartido por todas las pantallas: ajustes, UI de terminal y línea de estado."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        models_dir: Path | None = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        key_fn: Callable[[], str] | None = None,
        platform_info: PlatformInfo | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.models_dir = models_dir
        self.settings = MenuSettings()
        self._platform = platform_info or detect_platform()
        self._ui = TerminalUI(input_fn=input_fn, output_fn=output_fn, key_fn=key_fn)
        self._status: tuple[str, str] | None = None

    def _set_status(self, level: str, text: str) -> None:
        """Mensaje de estado (`ok`, `warn` o `err`); en modo texto se imprime ya."""
        self._status = (level, text)
        if not self._ui.interactive:
            self._ui.emit_lines([f"  {text}"])

    def _report_error(self, exc: Exception, title: str) -> None:
        """Explica el error en palabras claras y guarda el original para verlo o copiarlo."""
        from curituber.app.error_screen import show_error
        from curituber.app.friendly_errors import explain, save_details

        report = explain(exc, title=title)
        log = save_details(report, self.cache_dir)
        self._set_status("err", f"{title}: {report.reason}")
        self._ui.clear()
        show_error(self._ui, report, log)

    def _active_label(self) -> str:
        """Nombre del avatar activo; si su archivo ya no existe, vuelve al maniquí."""
        glb = self.settings.active_glb
        if glb is None:
            return "Maniquí base"
        if not glb.is_file():
            self.settings.active_glb = None
            return "Maniquí base"
        info = inspect_cached_avatar(glb, self.cache_dir)
        extras = [kind_label(info)]
        if info.view_count > 1:
            extras.append(f"{info.view_count} vistas")
        return f"{info.name} ({', '.join(extras)})"

    def _status_box(self, width: int | None = None) -> list[str]:
        """Recuadro de cabecera: avatar activo, ajustes en vivo, sistema y aviso."""
        n_av, total_mb, _ = cache_summary(self.cache_dir)
        s = self.settings
        pip = "sí" if s.show_cam else "no"
        vcam_tag = f" · VCam={s.vcam_bg}" if s.virtual_cam else ""
        lines = [
            f"{self._ui.bold('Avatar activo')} : {self._active_label()}",
            (
                f"{self._ui.bold('En vivo')}       : encuadre={s.framing} · fondo={s.bg_mode} · "
                f"PIP={pip}{vcam_tag}"
            ),
            (
                f"{self._ui.bold('Sistema')}       : {self._platform.os_label} · caché={n_av} "
                f"({total_mb:.1f} MB)"
            ),
        ]
        if self._status is not None:
            lvl, msg = self._status
            if lvl == "ok":
                tag = self._ui.ok("✓")
            elif lvl == "warn":
                tag = self._ui.warn("!")
            else:
                tag = self._ui.err("✗")
            lines.extend(("---", f"{tag} {msg}"))
        return self._ui.render_box("CURITUBER · Avatar 3D en tiempo real", lines, width=width)

    def _launch_avatar(self, glb: Path | None) -> None:
        """Inicia el modo en vivo con `glb` (o el maniquí) y resume FPS y RAM."""
        from curituber.app.avatar_runner import run_avatar_loop

        s = self.settings
        target = glb if glb is not None else ensure_default_mannequin(self.cache_dir)
        headless = s.virtual_cam and s.headless_vcam
        hint = "Ctrl+C para detener" if headless else "cierra con Q o ESC para volver"
        self._ui.emit_lines([f"  Iniciando avatar 3D con {target.name} ({hint})..."])
        with self._ui.busy():
            stats = run_avatar_loop(
                glb_path=target,
                device=s.device,
                pose_variant=s.pose_model,
                enable_face=s.enable_face,
                hands_mode=s.hands_mode,
                enable_mic=s.enable_mic,
                bg_mode=s.bg_mode,
                show_cam=s.show_cam,
                camera_framing=s.framing,
                headless=headless,
                mirror=s.mirror,
                virtual_cam=s.virtual_cam,
                vcam_bg=s.vcam_bg,
                borderless=s.borderless,
            )
        self._set_status(
            "ok",
            f"Sesión terminada: {stats.frames} frames · {stats.avg_fps:.1f} FPS · "
            f"{stats.peak_rss_mb:.0f} MB RAM",
        )
