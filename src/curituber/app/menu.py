"""Menú interactivo ligero en terminal (Linux, Windows y macOS) con secciones y flechas.

`TerminalMenu` junta las pantallas de `menu_avatars.py`, `menu_video.py` y `menu_setup.py`
y añade el bucle del menú principal.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from curituber.app.menu_avatars import AvatarScreens
from curituber.app.menu_base import MenuSettings, clean_user_path, find_index
from curituber.app.menu_setup import SetupScreens
from curituber.app.menu_video import VideoScreens
from curituber.app.model_spin import MenuSpin
from curituber.app.tui import MenuItem, menu_section
from curituber.avatar.catalog import cache_summary

__all__ = ["MenuSettings", "TerminalMenu", "clean_user_path", "run_menu"]

# Título del aviso de error según la opción del menú que falló.
_ERROR_TITLES = {
    "live": "No se pudo iniciar el modo en vivo",
    "video": "No se pudo procesar el video",
    "avatars": "Algo falló en Mis avatares",
    "import": "No se pudo importar el personaje",
    "prompts": "No se pudo copiar el prompt",
    "config": "Algo falló al configurar",
    "stream": "Algo falló en la guía de streaming",
    "tools": "Falló el diagnóstico o la descarga de modelos",
}


class TerminalMenu(AvatarScreens, VideoScreens, SetupScreens):
    """Interfaz TUI organizada por secciones con soporte Linux, Windows y macOS."""

    # --- Bucle principal --------------------------------------------------------------------

    def run(self) -> int:
        """Bucle del menú principal: muestra las opciones y ejecuta la elegida."""
        spin = MenuSpin(self._ui, self.cache_dir)  # Avatar actual girando a la derecha
        try:
            return self._main_loop(spin)
        finally:
            spin.close()

    def _main_loop(self, spin: MenuSpin) -> int:
        actions: dict[str, Callable[[], None]] = {
            "live": self.action_run_live,
            "video": self.action_video,
            "avatars": self.action_my_avatars,
            "import": self.action_import,
            "prompts": self.action_ai_prompts,
            "config": self.action_configure,
            "stream": self.action_streaming_setup,
            "tools": self.action_tools,
        }
        cur_val: str | None = "live"
        while True:
            n_av, _, _ = cache_summary(self.cache_dir)
            av_hint = (
                f"{n_av} guardado(s) · elegir, puntos, borrar"
                if n_av
                else "maniquí base / caché vacío"
            )
            main_items = [
                menu_section("MODOS"),
                MenuItem("live", "Avatar en vivo", key="1", hint="seguimiento 3D con cámara"),
                MenuItem(
                    "video",
                    "Reemplazar en video",
                    key="2",
                    hint="clip, personajes y render MP4",
                ),
                menu_section("AVATARES"),
                MenuItem("avatars", "Mis avatares", key="3", hint=av_hint),
                MenuItem(
                    "import",
                    "Importar personaje",
                    key="4",
                    hint="imagen, hoja 4 vistas o .glb",
                ),
                MenuItem(
                    "prompts",
                    "Prompts para hojas IA",
                    key="5",
                    hint="copiar plantilla",
                ),
                menu_section("AJUSTES"),
                MenuItem(
                    "config",
                    "Cámara y vista",
                    key="6",
                    hint="encuadre, fondo, VCam, PIP, pose",
                ),
                MenuItem(
                    "stream", "OBS y Cámara Virtual", key="7", hint="Linux / Windows / macOS"
                ),
                MenuItem(
                    "tools", "Diagnóstico y modelos", key="8", hint="cámara y descargas IA"
                ),
                menu_section("---"),
                MenuItem("exit", "Salir", key="0"),
            ]
            status = self._status_box()
            shown = spin.panel_for(self.settings.active_glb, len(status) + len(main_items) + 2)
            width = shown[1] if shown else None
            if width is not None:  # Más estrecho junto al avatar (el alto no cambia)
                status = self._status_box(width)
            choice, _ = self._ui.select(
                "Menú principal",
                main_items,
                header_boxes=[status],
                initial=find_index(main_items, cur_val),
                cancel_value="exit" if self._ui.interactive else None,
                footer="↑/↓ mover · Enter elegir · 0-8 atajo · Esc salir",
                prompt_text="  Opción [0-8]: ",
                width=width,
                animation=shown[0] if shown else None,
            )
            if choice in ("exit", "q", "salir") or self._ui.input_closed:
                self._ui.clear()
                self._ui.emit_lines(["  Hasta luego."])
                return 0
            if choice is None:
                continue
            cur_val = choice
            action = actions.get(choice)
            if action is None:
                self._set_status("warn", "Opción no reconocida.")
                continue
            try:
                action()
            except KeyboardInterrupt:
                self._set_status("warn", "Cancelado con Ctrl+C.")
            except Exception as exc:  # noqa: BLE001 - un fallo en una opción no cierra el menú
                self._report_error(exc, _ERROR_TITLES.get(choice, "Algo salió mal"))


def run_menu(
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    key_fn: Callable[[], str] | None = None,
) -> int:
    """Lanza el menú interactivo ligero en terminal."""
    return TerminalMenu(
        cache_dir=cache_dir,
        models_dir=models_dir,
        input_fn=input_fn,
        output_fn=output_fn,
        key_fn=key_fn,
    ).run()
