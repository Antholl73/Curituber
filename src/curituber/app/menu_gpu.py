"""Pantalla TUI «Gráfica (GPU)»: ver si se usa la NVIDIA, activarla o desactivarla."""

from __future__ import annotations

import sys

from curituber.app.menu_base import MenuBase
from curituber.app.tui import MenuItem, menu_section


class GpuScreens(MenuBase):
    """Estado de la aceleración por gráfica y reparación de ONNX Runtime GPU."""

    def _gpu_menu_label(self) -> str:
        """Texto corto para las listas (sin lanzar la comprobación lenta)."""
        from curituber.app import gpu_setup

        if not self.settings.prefer_gpu:
            return "desactivada (solo CPU)"
        status = gpu_setup._cached_status
        if status is None:
            return "auto"
        if status.using_gpu:
            return f"sí · {status.gpu_name or status.accelerator}"
        if status.can_enable:
            return "sin usar (se puede activar)"
        return "no disponible (CPU)"

    def _probe_gpu(self, *, refresh: bool = False):  # noqa: ANN202 - GpuStatus (import perezoso)
        from curituber.app.gpu_setup import gpu_status

        self._ui.emit_lines(["  Comprobando la gráfica y ONNX Runtime..."])
        with self._ui.busy():
            return gpu_status(refresh=refresh)

    def _gpu_box(self, status) -> list[str]:  # noqa: ANN001
        b = self._ui.bold
        lines = [
            f"{b('Gráfica')}      : {status.gpu_name or 'no se detectó NVIDIA'}"
            + (f" · {status.vram_mb} MB" if status.vram_mb else ""),
            f"{b('ONNX Runtime')} : {status.ort_version or '?'} · "
            f"{', '.join(p.replace('ExecutionProvider', '') for p in status.available_providers) or '?'}",
            f"{b('Usar gráfica')} : {'sí' if self.settings.prefer_gpu else 'no (solo CPU)'}",
            "---",
        ]
        tag = self._ui.ok("✓") if status.using_gpu else self._ui.warn("!")
        lines.append(f"{tag} {status.summary()}")
        if status.has_conflict:
            lines.extend(
                (
                    "Están instalados a la vez «onnxruntime» (CPU) y «onnxruntime-gpu», y el de CPU",
                    "tapa al de GPU. Pasa al ejecutar «uv sync» o «uv run» sin «--no-group cpu».",
                )
            )
        if status.using_gpu:
            lines.append(
                self._ui.dim(
                    "Con la gráfica, las máscaras y el borrado usan pasos más finos (más calidad)."
                )
            )
        elif status.can_enable:
            lines.append(self._ui.dim("Activarla acelera mucho las máscaras (SAM 2.1) y el borrado (LaMa)."))
        if status.probe_error:
            lines.append(self._ui.dim(f"Detalle: {status.probe_error}"))
        if self._status is not None:
            lvl, msg = self._status
            mark = self._ui.ok("✓") if lvl == "ok" else (self._ui.warn("!") if lvl == "warn" else self._ui.err("✗"))
            lines.extend(("---", f"{mark} {msg}"))
        return self._ui.render_box("Gráfica (GPU)", lines)

    def _enable_gpu(self, status) -> None:  # noqa: ANN001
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
                    f"Comando: {shown}",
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

    def action_gpu(self) -> None:
        """Ver el estado de la gráfica, activarla o desactivarla."""
        status = self._probe_gpu()
        cur_val: str | None = "toggle"
        while True:
            options: list[MenuItem] = [
                MenuItem(
                    "toggle",
                    f"Usar la gráfica : {'sí' if self.settings.prefer_gpu else 'no (solo CPU)'}",
                    key="1",
                    hint="←/→",
                ),
            ]
            if status.can_enable:
                options.append(
                    MenuItem(
                        "enable",
                        "Activar gráfica NVIDIA",
                        key="2",
                        hint="instala ONNX Runtime GPU",
                    )
                )
            options.extend(
                (
                    MenuItem("refresh", "Volver a comprobar", key="3"),
                    menu_section("---"),
                    MenuItem("back", "Volver", key="0"),
                )
            )
            idx = next((i for i, it in enumerate(options) if it.value == cur_val), 0)
            choice, _ = self._ui.select(
                "",
                options,
                header_boxes=[self._gpu_box(status)],
                initial=idx,
                cancel_value="back",
                allow_left_right=True,
                footer="↑/↓ mover · Enter elegir · Esc volver",
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            if choice == "toggle":
                self.settings.prefer_gpu = not self.settings.prefer_gpu
            elif choice == "enable":
                self._enable_gpu(status)
                from curituber.app.gpu_setup import gpu_status

                status = gpu_status()
                cur_val = "toggle"
            elif choice == "refresh":
                status = self._probe_gpu(refresh=True)
