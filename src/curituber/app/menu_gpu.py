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
        providers = ", ".join(p.replace("ExecutionProvider", "") for p in status.available_providers)
        tag = ui.ok("✓") if status.using_gpu else ui.warn("!")
        inner = ui.box_width() - 4
        lines = [
            info_line(ui, "Gráfica", gpu_txt),
            info_line(ui, "ONNX Runtime", f"{status.ort_version or '?'} · {providers or '?'}"),
        ]
        notes = [status.summary()]
        if status.has_conflict:
            notes.append("«onnxruntime» (CPU) tapa a «onnxruntime-gpu»: pasa con «uv sync» sin opciones.")
        if status.using_gpu:
            notes.append("Con la gráfica, máscaras y borrado de video usan pasos más finos.")
        elif status.can_enable:
            notes.append("Activarla acelera mucho la importación y el video (SAM 2.1, LaMa).")
        if status.probe_error:
            notes.append(f"Detalle: {status.probe_error}")
        for i, note in enumerate(notes):
            wrapped = wrap_lines(note, inner - 2)
            if i == 0:  # El resumen lleva la marca ✓ / !; el resto va en gris
                lines.append(f"{tag} {wrapped[0]}")
                lines.extend(f"  {w}" for w in wrapped[1:])
            else:
                lines.extend(ui.dim(f"  {w}") for w in wrapped)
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
        from curituber.app.gpu_setup import (
            enable_gpu_command,
            onnxruntime_loaded_here,
            run_enable_gpu,
        )

        extra = status.recommended_extra
        cmd = enable_gpu_command(extra)
        if cmd is None:
            self._set_status(
                "err",
                "No se encontró «uv» o la carpeta del proyecto. Ejecuta en la carpeta de Curituber: "
                f"uv sync --no-group cpu --extra {extra}",
            )
            return
        shown = "uv " + " ".join(cmd[1:])
        size_note = (
            "Usa el CUDA 13 y cuDNN 9 que ya tienes instalados."
            if extra == "gpu"
            else "Descargará CUDA y cuDNN desde PyPI (~1.5 GB la primera vez)."
        )
        self._ui.clear()
        self._ui.emit_lines(
            self._ui.render_box(
                "Activar gráfica NVIDIA",
                [
                    "Se dejará instalado solo ONNX Runtime GPU (quitando el de CPU que lo tapa).",
                    size_note,
                    "---",
                    info_line(self._ui, "Comando", shown),
                    self._ui.dim("Si algo va mal, vuelve atrás con: uv sync"),
                ],
            )
        )
        if sys.platform == "win32" and onnxruntime_loaded_here():
            self._set_status(
                "warn",
                f"En Windows hay que cerrar Curituber antes. Ciérralo y ejecuta: {shown}",
            )
            return
        if not self._ui.confirm("¿Instalar ONNX Runtime GPU ahora?", default=True):
            self._set_status("warn", "No se cambió nada.")
            return
        with self._ui.busy():
            ok, msg = run_enable_gpu(extra, on_line=lambda line: self._ui.emit_lines([f"    {line}"]))
        if not ok:
            self._set_status("err", f"No se pudo activar la gráfica: {msg.splitlines()[-1] if msg else ''}")
            return
        new_status = self._probe_gpu(refresh=True)
        self.settings.prefer_gpu = True
        if new_status.using_gpu:
            restart = (
                " Reinicia Curituber para usarla también al importar personajes."
                if onnxruntime_loaded_here()
                else ""
            )
            self._set_status("ok", f"Gráfica activada: {new_status.gpu_name or 'NVIDIA'}.{restart}")
        else:
            self._set_status("warn", f"Instalado, pero aún no se usa: {new_status.summary()}")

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
            options: list[MenuItem] = [
                menu_section("GRÁFICA"),
                setting_item(
                    "toggle",
                    "Usar la gráfica",
                    "sí" if self.settings.prefer_gpu else "no (solo CPU)",
                    key="1",
                ),
            ]
            if status.can_enable:
                options.append(
                    MenuItem("enable", "Activar gráfica NVIDIA", key="2", hint="instala ONNX Runtime GPU")
                )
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
                cur = "toggle"
            elif choice == "refresh":
                status = self._probe_gpu(refresh=True)
            elif choice == "download":
                self._download_models(None, "los modelos")
            elif choice == "download_video":
                self._download_models(list(VIDEO_MODEL_KEYS), "los modelos de video")
            elif choice == "list":
                self._show_models(rows)
