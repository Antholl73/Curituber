"""Base del menú de terminal: preferencias, piezas comunes de las pantallas y lanzar en vivo.

Todas las pantallas se construyen igual para que el menú se vea de una pieza:
- arriba, un recuadro con el nombre de la pantalla, su contexto y el último aviso (`_screen_box`);
- debajo, la lista de opciones sin título, agrupada en secciones (`PASOS`, `OPCIONES`...), con
  las filas de valores alineadas (`setting_item`) y `[0] Volver` al final (`back_items`);
- el mismo pie de teclas (`FOOTER_PICK` o `FOOTER_SETTINGS`);
- las tareas largas (importar, generar video) con la misma barra y Esc dos veces para cancelar
  (`_run_task`).

Las pantallas se reparten en mezclas (`menu_avatars.py`, `menu_import.py`, `menu_video.py`,
`menu_setup.py`, `menu_gpu.py`) que heredan de `MenuBase`; `menu.py` las une en `TerminalMenu`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, TypeVar

from curituber.app.menu_prefs import (
    FLAG,
    Pref,
    apply_prefs,
    choice_pref,
    dump_prefs,
    prefs_path,
    read_prefs,
    write_prefs,
)
from curituber.app.pasted_path import normalize_pasted_path
from curituber.app.tui import MenuItem, TerminalUI, menu_section
from curituber.assets.mannequin import ensure_default_mannequin
from curituber.avatar.catalog import CachedAvatar, inspect_cached_avatar
from curituber.output.platform_setup import PlatformInfo, detect_platform

BG_CHOICES = ("transparent", "green", "dark")
VCAM_BG_CHOICES = ("green", "dark", "blue")
BG_LABELS = {"transparent": "transparente", "green": "verde", "dark": "oscuro"}
VCAM_BG_LABELS = {"green": "verde", "dark": "oscuro", "blue": "azul"}
FRAMING_CHOICES = ("auto", "stream", "upper", "full")
FRAMING_LABELS = {
    "auto": "automático",
    "stream": "stream (abdomen arriba)",
    "upper": "medio cuerpo",
    "full": "cuerpo entero",
}
FRAMING_SHORT = {"auto": "auto", "stream": "stream", "upper": "medio cuerpo", "full": "entero"}
POSE_CHOICES = ("full", "lite")
POSE_LABELS = {"full": "completo (más preciso)", "lite": "ligero (más rápido)"}
HANDS_CHOICES = ("auto", "always", "off")
HANDS_LABELS = {"auto": "automático", "always": "siempre", "off": "no"}
OS_ORDER = ("linux", "windows", "macos")
OS_LABELS = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}

FOOTER_PICK = "↑/↓ mover · Enter elegir · Esc volver"
FOOTER_SETTINGS = "↑/↓ mover · Enter elegir · ←/→ cambiar · Esc volver"
CANCEL_HINT = "Esc dos veces o Ctrl+C: cancelar"
_LABEL_WIDTH = 18  # Ancho de la etiqueta en las filas «Etiqueta : valor» de las listas
_INFO_WIDTH = 13  # Ancho de la etiqueta en los recuadros de cabecera

T = TypeVar("T")


@dataclass
class MenuSettings:
    """Preferencias del menú; se guardan entre sesiones según `LIVE_PREFS` (ver `menu_prefs`)."""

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


def _load_glb(raw: Any) -> Path:
    if not isinstance(raw, str) or not raw:
        raise TypeError("se esperaba una ruta")
    path = Path(raw)
    if not path.is_file():
        raise ValueError("el avatar ya no existe")
    return path


def _dump_glb(path: Path | None) -> str | None:
    return None if path is None else str(path.absolute())


def _load_device(raw: Any) -> int | str:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    raise ValueError(f"cámara no válida: {raw!r}")


# Ajustes de `MenuSettings` que se recuerdan al volver a abrir Curituber (sección «live»).
LIVE_PREFS: dict[str, Pref] = {
    "active_glb": Pref(load=_load_glb, dump=_dump_glb),
    "device": Pref(load=_load_device),
    "pose_model": choice_pref(POSE_CHOICES),
    "hands_mode": choice_pref(HANDS_CHOICES),
    "enable_face": FLAG,
    "enable_mic": FLAG,
    "bg_mode": choice_pref(BG_CHOICES),
    "framing": choice_pref(FRAMING_CHOICES),
    "show_cam": FLAG,
    "mirror": FLAG,
    "prefer_gpu": FLAG,
    "virtual_cam": FLAG,
    "vcam_bg": choice_pref(VCAM_BG_CHOICES),
    "borderless": FLAG,
    "headless_vcam": FLAG,
}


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


def yes_no(flag: bool) -> str:
    return "sí" if flag else "no"


def setting_item(value: str, label: str, current: str, *, key: str, hint: str = "") -> MenuItem:
    """Fila de un ajuste, `Etiqueta        : valor`, alineada con las demás de cualquier pantalla."""
    return MenuItem(value, f"{label:<{_LABEL_WIDTH}} : {current}", key=key, hint=hint)


def info_line(ui: TerminalUI, label: str, value: str) -> str:
    """Línea de un recuadro de cabecera, `Etiqueta : valor`, con la etiqueta en negrita."""
    return f"{ui.bold(f'{label:<{_INFO_WIDTH}}')} : {value}"


def back_items(*before: MenuItem, label: str = "Volver") -> list[MenuItem]:
    """Separador, las opciones de `before` (p. ej. «Limpiar caché») y `[0] Volver`.

    Así terminan todas las listas del menú.
    """
    return [menu_section("---"), *before, MenuItem("back", label, key="0")]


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
        self._prefs_path = prefs_path()
        self._prefs_saved = read_prefs(self._prefs_path)
        apply_prefs(self.settings, self._prefs_saved.get("live", {}), LIVE_PREFS)
        self._prefs_written = self._collect_prefs()
        self._prefs_warned = False

    # --- Ajustes guardados ------------------------------------------------------------------

    def _pref_sections(self) -> dict[str, tuple[object, Mapping[str, Pref]]]:
        """Secciones del archivo de ajustes y de dónde salen (las pantallas añaden las suyas)."""
        return {"live": (self.settings, LIVE_PREFS)}

    def _collect_prefs(self) -> dict[str, dict[str, Any]]:
        # Una sección que esta sesión aún no abrió (p. ej. «video») se conserva tal cual.
        sections = dict(self._prefs_saved)
        for name, (target, rules) in self._pref_sections().items():
            sections[name] = dump_prefs(target, rules)
        return sections

    def _save_prefs(self) -> None:
        """Guarda los ajustes si cambiaron desde la última vez.

        Se llama antes de dibujar cada pantalla y de abrir el modo en vivo: un cambio queda
        guardado aunque luego se cierre la terminal o algo se cuelgue.
        """
        current = self._collect_prefs()
        if current == self._prefs_written:
            return
        try:
            write_prefs(self._prefs_path, current)
        except OSError as exc:
            if not self._prefs_warned:  # Avisa una vez; los ajustes siguen valiendo en esta sesión
                self._prefs_warned = True
                self._set_status("warn", f"No se pudieron guardar los ajustes: {exc}")
            return
        self._prefs_written = current

    # --- Piezas comunes de las pantallas ----------------------------------------------------

    def _status_lines(self) -> list[str]:
        """Último aviso (✓, ! o ✗) para el pie de cualquier recuadro de cabecera."""
        if self._status is None:
            return []
        lvl, msg = self._status
        if lvl == "ok":
            tag = self._ui.ok("✓")
        elif lvl == "warn":
            tag = self._ui.warn("!")
        else:
            tag = self._ui.err("✗")
        return ["---", f"{tag} {msg}"]

    def _screen_box(self, title: str, lines: list[str], width: int | None = None) -> list[str]:
        """Recuadro de cabecera de una pantalla: su contexto y, debajo, el último aviso."""
        self._pull_gpu_notice()
        return self._ui.render_box(title, [*lines, *self._status_lines()], width=width)

    def _screen(
        self,
        title: str,
        context: list[str],
        items: list[MenuItem],
        *,
        current: str | None = None,
        settings: bool = False,
        footer: str | None = None,
        preview_fn: Callable[[MenuItem, int], list[str]] | None = None,
    ) -> tuple[str | None, str]:
        """Dibuja una pantalla estándar y devuelve `(opción, acción)`; Esc = `back`.

        `settings=True` deja cambiar los valores con ←/→ (la acción es `LEFT` o `RIGHT`).
        """
        self._save_prefs()  # Lo cambiado en la pantalla anterior ya queda guardado
        return self._ui.select(
            "",
            items,
            header_boxes=[self._screen_box(title, context)],
            initial=find_index(items, current),
            cancel_value="back",
            allow_left_right=settings,
            footer=footer or (FOOTER_SETTINGS if settings else FOOTER_PICK),
            preview_fn=preview_fn,
        )

    def _read_key_timeout(self, timeout: float) -> str:
        from curituber.app.keys import read_key

        return read_key(timeout)

    def _run_task(
        self,
        title: str,
        info: list[str],
        work: Callable[[Callable[[Any], None], threading.Event], T],
        *,
        cancelled_text: str,
    ) -> T | None:
        """Ejecuta una tarea larga con el recuadro de datos, la barra por fases y la cancelación.

        `work(on_progress, cancel_event)` hace el trabajo; si el usuario cancela (Esc dos veces o
        Ctrl+C) se deja `cancelled_text` como aviso y se devuelve None.
        """
        from curituber.app import gpu_setup
        from curituber.app.progress_ui import EscCancelWatcher, StageProgressPrinter
        from curituber.core.tasks import TaskCancelled

        if gpu_setup.probing():  # No lanzar ONNX Runtime mientras se está reparando
            self._ui.emit_lines(["  Esperando a que termine de comprobarse la gráfica..."])
            with self._ui.busy():
                gpu_setup.wait_ready()
        self._ui.emit_lines(
            ["", *self._ui.render_box(title, [*info, "---", self._ui.dim(CANCEL_HINT)])]
        )
        inline = self._ui.real_terminal
        printer = StageProgressPrinter(
            lambda line: self._ui.emit_lines([line]), inline=inline, width=self._ui.box_width()
        )
        cancel = threading.Event()
        watcher = (
            EscCancelWatcher(
                cancel,
                self._read_key_timeout,
                on_first_press=lambda: printer.set_note("Esc otra vez para cancelar"),
                on_cancel=lambda: printer.set_note("cancelando…"),
            )
            if inline
            else None
        )
        try:
            with self._ui.busy():
                if watcher is not None:
                    watcher.__enter__()
                try:
                    result = work(printer, cancel)
                finally:
                    if watcher is not None:
                        watcher.__exit__(None, None, None)
        except TaskCancelled:
            printer.close(success=False)
            self._set_status("warn", cancelled_text)
            return None
        except BaseException:
            printer.close(success=False)
            raise
        printer.close()
        return result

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

    def _gpu_menu_label(self) -> str:
        """Estado corto de la gráfica para listas y cabeceras (sin lanzar la comprobación lenta)."""
        from curituber.app import gpu_setup

        if not self.settings.prefer_gpu:
            return "desactivada (solo CPU)"
        phase = gpu_setup.background_phase()
        if phase:
            return f"{phase}…"
        status = gpu_setup._cached_status
        if status is None:
            return "sin comprobar"
        if status.using_gpu:
            return f"sí · {status.gpu_name or status.accelerator}"
        action = status.action
        if action is not None:  # «tapada… · Reparar», «sin activar · Activar»…
            return f"{status.problem} · {action.label.split()[0].lower()} en «Gráfica»"
        return f"no ({status.problem})"

    def _pull_gpu_notice(self) -> None:
        """Muestra una vez el resultado de la reparación automática de la gráfica."""
        from curituber.app import gpu_setup

        msg = gpu_setup.auto_repair_message
        if msg:
            gpu_setup.auto_repair_message = ""
            self._set_status("ok" if msg.startswith("Gráfica reparada") else "warn", msg)

    def _status_box(self, width: int | None = None) -> list[str]:
        """Recuadro del menú principal: avatar activo, ajustes en vivo, sistema y aviso."""
        s = self.settings
        live = [
            f"encuadre {FRAMING_SHORT.get(s.framing, s.framing)}",
            f"fondo {BG_LABELS.get(s.bg_mode, s.bg_mode)}",
        ]
        if s.show_cam:
            live.append("cámara PIP")
        if s.virtual_cam:
            live.append(f"VCam {VCAM_BG_LABELS.get(s.vcam_bg, s.vcam_bg)}")
        lines = [
            info_line(self._ui, "Avatar activo", self._active_label()),
            info_line(self._ui, "En vivo", " · ".join(live)),
            info_line(self._ui, "Sistema", self._platform.os_label),
            info_line(self._ui, "Gráfica", self._gpu_menu_label()),
        ]
        return self._screen_box("CURITUBER", lines, width=width)

    def _launch_avatar(self, glb: Path | None) -> None:
        """Inicia el modo en vivo con `glb` (o el maniquí) y resume FPS y RAM."""
        from curituber.app.avatar_runner import run_avatar_loop

        self._save_prefs()  # Por si el modo en vivo se cuelga: lo elegido no se pierde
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
