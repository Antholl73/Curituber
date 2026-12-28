"""Pantalla «Gráfica y modelos IA»: usar la NVIDIA (activarla si hace falta) y los modelos locales.

Es el único sitio donde se cambia la gráfica: «Importar personaje» y «Reemplazar en video»
abren esta misma pantalla desde su opción «Gráfica».
"""

from __future__ import annotations

import sys

from curituber.app.menu_base import MenuBase, back_items, info_line, setting_item
from curituber.app.tui import MenuItem, menu_section, wrap_lines
from curituber.assets.models import (
    MODEL_SPECS,
    SAM21_MODEL_KEYS,
    VIDEO_MODEL_KEYS,
    ensure_models,
    get_models_dir,
)


def _model_rows(models_dir):
    """`(nombre, uso, instalado, MB)` de cada modelo (SAM 2.1 cuenta como uno de 6 archivos)."""
    m_dir = get_models_dir(models_dir)
    rows: list[tuple[str, str, bool, float]] = []
    sam = set(SAM21_MODEL_KEYS)
    sam_done = False
    for key, spec in MODEL_SPECS.items():
        if key in sam:
            if sam_done:
                continue
            sam_done = True
            paths = [m_dir / MODEL_SPECS[k].filename for k in SAM21_MODEL_KEYS]
            present = [p for p in paths if p.is_file()]
            mb = sum(p.stat().st_size for p in present) / (1024 * 1024)
            rows.append(("sam21_tiny", "video", len(present) == len(paths), mb))
            continue
        path = m_dir / spec.filename
        mb = path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0
        rows.append((key, spec.group, path.is_file(), mb))
    return rows


def _ort_label(status) -> str:
    """Qué ONNX Runtime hay instalado (el de CPU, el de la gráfica o los dos chocando)."""
    if status.has_conflict:
        kind = "CPU y GPU a la vez"
    elif status.ort_gpu_installed:
        kind = "GPU"
        if status.cuda_pip_installed:
            kind += " + CUDA de PyPI"
    elif status.ort_cpu_installed:
        kind = "solo CPU"
    else:
        kind = "no instalado"
    return f"{status.ort_version} · {kind}" if status.ort_version else kind


def _gpu_notes(status) -> list[str]:
    """Una o dos frases que explican el estado y qué hará el botón."""
    if status.using_gpu:
        return ["Importar y video ya la usan; en video, máscaras y borrado van con pasos más finos."]
    notes: list[str] = []
    action = status.action
    if action is not None and action.kind == "repair":
        notes.append(
            "Un «uv run» (o «uv sync» sin opciones) volvió a instalar el ONNX Runtime de CPU. "
            "«Reparar» lo quita; para que no pase, abre Curituber con ./scripts/menu.sh."
        )
    elif action is not None:
        notes.append("Activarla hace la importación y, sobre todo, el video varias veces más rápidos.")
    if status.probe_error:
        notes.append(f"Detalle: {status.probe_error}")
    return notes


class GpuScreens(MenuBase):
    """Aceleración por gráfica, reparación de ONNX Runtime GPU y modelos de IA."""

    def _probe_gpu(self, *, refresh: bool = False):
        from curituber.app.gpu_setup import gpu_status

        self._ui.emit_lines(["  Comprobando la gráfica y ONNX Runtime..."])
        with self._ui.busy():
            return gpu_status(refresh=refresh)

    def _gpu_context(self, status, rows) -> list[str]:
        ui = self._ui
        gpu_txt = status.gpu_name or "no se detectó NVIDIA"
        if status.vram_mb:
            gpu_txt += f" · {status.vram_mb} MB"
        if status.using_gpu and not self.settings.prefer_gpu:
            state = ui.warn("! lista, pero desactivada en «Usar la gráfica» (se usa la CPU)")
        elif status.using_gpu:
            state = ui.ok(f"✓ {status.problem}")
        elif status.action is not None:
            state = ui.warn(f"! {status.problem} · se usa la CPU")
        else:
            state = f"{status.problem} · se usa la CPU"
        lines = [
            info_line(ui, "Gráfica", gpu_txt),
            info_line(ui, "Estado", state),
            info_line(ui, "ONNX Runtime", _ort_label(status)),
        ]
        inner = ui.box_width() - 4
        for note in _gpu_notes(status):
            lines.extend(ui.dim(w) for w in wrap_lines(note, inner))
        installed = [r for r in rows if r[2]]
        missing = [r[0] for r in rows if not r[2]]
        total_mb = sum(r[3] for r in installed)
        models_txt = f"{len(installed)}/{len(rows)} instalados · {total_mb:.0f} MB"
        if missing:
            models_txt += f" · faltan: {', '.join(missing)}"
        lines.extend(("---", info_line(ui, "Modelos", models_txt)))
        return lines

    def _show_models(self, rows) -> None:
        ui = self._ui
        lines = []
        for name, group, ok, mb in rows:
            state = ui.ok(f"{mb:6.1f} MB") if ok else ui.warn("  falta  ")
            lines.append(f"{name:<14} {ui.dim(f'[{group}]'):<10} {state}")
        lines.extend(("---", ui.dim(f"Carpeta: {get_models_dir(self.models_dir)}")))
        ui.clear()
        ui.emit_lines(ui.render_box("Modelos instalados", lines))
        ui.pause("Pulsa una tecla para volver...")

    def _enable_gpu(self, status) -> None:
        """Hace lo que diga `status.action` (reparar, activar o bajar CUDA) tras contarlo."""
        from curituber.app.gpu_setup import (
            enable_gpu_command,
            onnxruntime_loaded_here,
            run_enable_gpu,
        )

        action = status.action
        if action is None:
            return
        cmd = enable_gpu_command(action.extra)
        if cmd is None:
            self._set_status(
                "err",
                "No se encontró «uv» o la carpeta del proyecto. Ejecuta en la carpeta de Curituber: "
                f"uv sync --no-group cpu --extra {action.extra}",
            )
            return
        shown = "uv " + " ".join(cmd[1:])
        ui = self._ui
        ui.clear()
        ui.emit_lines(
            ui.render_box(
                action.label,
                [
                    *action.steps,
                    "No hace falta reiniciar: lo próximo que importes o generes ya la usará.",
                    "---",
                    *(ui.dim(w) for w in wrap_lines(f"Comando: {shown}", ui.box_width() - 4)),
                    ui.dim("Para volver a solo CPU: uv sync"),
                ],
            )
        )
        if sys.platform == "win32" and onnxruntime_loaded_here():
            self._set_status(
                "warn",
                f"En Windows hay que cerrar Curituber antes. Ciérralo y ejecuta: {shown}",
            )
            return
        if not ui.confirm(f"¿{action.label} ahora?", default=True):
            self._set_status("warn", "No se cambió nada.")
            return
        with ui.busy():
            ok, msg = run_enable_gpu(action.extra, on_line=lambda line: ui.emit_lines([f"    {line}"]))
        if not ok:
            self._set_status("err", f"No se pudo: {msg.splitlines()[-1] if msg else 'uv falló'}")
            return
        new_status = self._probe_gpu(refresh=True)
        if new_status.using_gpu:
            self.settings.prefer_gpu = True
            self._set_status("ok", f"Gráfica lista: {new_status.gpu_name or 'NVIDIA'} ({new_status.problem}).")
            return
        detail = f" · {new_status.probe_error}" if new_status.probe_error else ""
        self._set_status("warn", f"Instalado, pero sigue sin usarse: {new_status.problem}{detail}.")

    def _download_models(self, keys: list[str] | None, what: str) -> None:
        self._ui.emit_lines([f"  Comprobando y descargando {what}..."])
        with self._ui.busy():
            ensure_models(keys=keys, models_dir=get_models_dir(self.models_dir))
        self._set_status("ok", f"{what[0].upper()}{what[1:]}: listos.")

    def action_gpu(self) -> None:
        """7. Gráfica y modelos IA (también se abre desde «Importar» y «Video»)."""
        status = self._probe_gpu()
        cur: str | None = "toggle"
        while True:
            rows = _model_rows(self.models_dir)
            n_missing = sum(1 for r in rows if not r[2])
            video_names = {"sam21_tiny"} | {k for k in VIDEO_MODEL_KEYS if k not in SAM21_MODEL_KEYS}
            video_ok = all(r[2] for r in rows if r[0] in video_names)
            use_hint = ""
            if self.settings.prefer_gpu and not status.using_gpu:
                use_hint = "aún no está lista" if status.action is not None else "no disponible"
            options: list[MenuItem] = [
                menu_section("GRÁFICA"),
                setting_item(
                    "toggle",
                    "Usar la gráfica",
                    "sí" if self.settings.prefer_gpu else "no (solo CPU)",
                    key="1",
                    hint=use_hint,
                ),
            ]
            action = status.action
            if action is not None:
                options.append(MenuItem("enable", action.label, key="2", hint=action.hint))
            options += [
                MenuItem("refresh", "Volver a comprobar", key="3"),
                menu_section("MODELOS IA"),
                MenuItem(
                    "download",
                    "Descargar los que faltan",
                    key="4",
                    hint=f"faltan {n_missing}" if n_missing else "todos instalados",
                ),
                MenuItem(
                    "download_video",
                    "Descargar solo los de video",
                    key="5",
                    hint="instalados" if video_ok else "SAM 2.1 + LaMa",
                ),
                MenuItem("list", "Ver lista de modelos", key="6"),
                *back_items(),
            ]
            choice, act = self._screen(
                "Gráfica y modelos IA",
                self._gpu_context(status, rows),
                options,
                current=cur,
                settings=True,
            )
            if choice in (None, "back"):
                return
            cur = choice
            if choice == "toggle":
                self.settings.prefer_gpu = not self.settings.prefer_gpu
            elif act != "ENTER":
                continue  # ←/→ solo cambian valores
            elif choice == "enable":
                self._enable_gpu(status)
                from curituber.app.gpu_setup import gpu_status

                status = gpu_status()
                cur = "toggle" if status.action is None else "enable"
            elif choice == "refresh":
                status = self._probe_gpu(refresh=True)
            elif choice == "download":
                self._download_models(None, "los modelos")
            elif choice == "download_video":
                self._download_models(list(VIDEO_MODEL_KEYS), "los modelos de video")
            elif choice == "list":
                self._show_models(rows)
