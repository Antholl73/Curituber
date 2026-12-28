"""Pantallas de ajustes: prompts para IA, cámara/vista, guía OBS y diagnóstico de modelos."""

from __future__ import annotations

from curituber.app.ai_prompts import AI_SHEET_PROMPTS, PromptTemplate
from curituber.app.menu_base import (
    BG_CHOICES,
    FRAMING_CHOICES,
    FRAMING_LABELS,
    HANDS_CHOICES,
    OS_LABELS,
    OS_ORDER,
    POSE_CHOICES,
    VCAM_BG_CHOICES,
    cycle,
    find_index,
)
from curituber.app.menu_gpu import GpuScreens
from curituber.app.tui import MenuItem, copy_to_clipboard, menu_section, wrap_lines
from curituber.assets.models import (
    MODEL_SPECS,
    SAM21_MODEL_KEYS,
    VIDEO_MODEL_KEYS,
    ensure_models,
    get_models_dir,
)
from curituber.output.platform_setup import build_streaming_guide


class SetupScreens(GpuScreens):
    """Opciones 4-7 del menú principal: plantillas, configuración, streaming y diagnóstico."""

    # --- 4. Prompts para IA -----------------------------------------------------------------

    def action_ai_prompts(self) -> None:
        """4. Plantillas de prompt para pedir a una IA la hoja de 4 vistas."""
        by_key: dict[str, PromptTemplate] = {p.key: p for p in AI_SHEET_PROMPTS}
        cur_val: str | None = AI_SHEET_PROMPTS[0].key
        last_prompt = AI_SHEET_PROMPTS[0]
        while True:
            options = [
                MenuItem(p.key, p.title, key=str(i), hint="Enter copiar")
                for i, p in enumerate(AI_SHEET_PROMPTS, 1)
            ] + [
                menu_section("---"),
                MenuItem("plain", "Ver texto plano sin recuadro", key="t"),
                MenuItem("back", "Volver al menú principal", key="0"),
            ]

            # `fallback` fija la plantilla de esta vuelta (las opciones sin plantilla la muestran).
            def _preview(
                selected: MenuItem, width: int, fallback: PromptTemplate = last_prompt
            ) -> list[str]:
                tpl = by_key.get(selected.value, fallback)
                inner = max(24, width - 4)
                body = [self._ui.dim(tpl.summary), "---", *wrap_lines(tpl.text, inner)]
                return self._ui.render_box(
                    "Vista previa · adjunta tu imagen en la IA y pega este prompt",
                    body,
                    width=width,
                )

            choice, _ = self._ui.select(
                "Prompts para crear plantilla de 4 vistas con IA",
                options,
                header_boxes=[self._status_box()],
                preview_fn=_preview,
                initial=find_index(options, cur_val),
                cancel_value="back",
                footer=(
                    "↑/↓ ver plantilla · Enter copiar al portapapeles · [t] texto plano · Esc "
                    "volver"
                ),
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            if choice in by_key:
                last_prompt = by_key[choice]
                ok, method = copy_to_clipboard(last_prompt.text)
                if ok:
                    self._set_status("ok", f"Prompt copiado al portapapeles ({method}).")
                else:
                    self._set_status(
                        "warn",
                        f"No se pudo copiar automáticamente ({method}); usa [t].",
                    )
                if not self._ui.interactive:
                    self._ui.emit_lines([last_prompt.text])
                    return
            elif choice == "plain":
                self._ui.clear()
                self._ui.emit_lines([f"--- {last_prompt.title} ---", "", last_prompt.text, ""])
                self._ui.pause("Selecciona o pulsa Enter para volver...")

    # --- 5. Configurar cámara y vista -------------------------------------------------------

    def action_configure(self) -> None:
        """5. Vista, cámara virtual y tracking (←/→ cambian los valores)."""
        s = self.settings
        cur_val: str | None = "framing"
        while True:
            vcam_hint = "v4l2loopback" if self._platform.os_key == "linux" else "OBS Virtual Cam"
            options = [
                menu_section("VISTA Y ENCUADRE"),
                MenuItem(
                    "framing",
                    f"Encuadre        : {FRAMING_LABELS.get(s.framing, s.framing)}",
                    key="1",
                    hint="←/→ cambiar",
                ),
                MenuItem("bg", f"Fondo ventana   : {s.bg_mode}", key="2", hint="←/→ cambiar"),
                MenuItem("pip", f"Cámara PIP      : {'sí' if s.show_cam else 'no'}", key="3"),
                MenuItem(
                    "borderless",
                    f"Sin bordes (OBS): {'sí' if s.borderless else 'no'}",
                    key="4",
                ),
                menu_section("CÁMARA VIRTUAL"),
                MenuItem(
                    "vcam",
                    f"Cámara virtual  : {'sí' if s.virtual_cam else 'no'}",
                    key="v",
                    hint=vcam_hint,
                ),
                MenuItem(
                    "vcam_bg",
                    f"Fondo VCam      : {s.vcam_bg}",
                    key="o",
                    hint="←/→ cambiar",
                ),
                MenuItem(
                    "headless",
                    f"Solo VCam (sin ventana): {'sí' if s.headless_vcam else 'no'}",
                    key="h",
                ),
                menu_section("TRACKING Y HARDWARE"),
                MenuItem(
                    "pose",
                    f"Modelo Pose     : {s.pose_model}",
                    key="5",
                    hint="←/→ cambiar",
                ),
                MenuItem(
                    "hands",
                    f"Tracking manos  : {s.hands_mode}",
                    key="6",
                    hint="←/→ cambiar",
                ),
                MenuItem(
                    "face",
                    f"Tracking cara   : {'sí' if s.enable_face else 'no'}",
                    key="7",
                ),
                MenuItem(
                    "mic",
                    f"Lip-sync mic    : {'sí' if s.enable_mic else 'no'}",
                    key="8",
                ),
                MenuItem("mirror", f"Espejo cámara   : {'sí' if s.mirror else 'no'}", key="9"),
                MenuItem("device", f"Cámara (device) : {s.device}", key="d"),
                MenuItem(
                    "gpu",
                    f"GPU al importar : {'sí (auto)' if s.prefer_gpu else 'solo CPU'}",
                    key="g",
                ),
                menu_section("---"),
                MenuItem("back", "Volver al menú principal", key="0"),
            ]
            choice, act = self._ui.select(
                "Configuración de cámara, vista y streaming",
                options,
                header_boxes=[self._status_box()],
                initial=find_index(options, cur_val),
                cancel_value="back",
                allow_left_right=True,
                footer="↑/↓ mover · Enter o ←/→ cambiar · Esc volver",
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            step = -1 if act == "LEFT" else 1
            if choice == "framing":
                s.framing = cycle(FRAMING_CHOICES, s.framing, step)
            elif choice == "bg":
                s.bg_mode = cycle(BG_CHOICES, s.bg_mode, step)
            elif choice == "pip":
                s.show_cam = not s.show_cam
            elif choice == "borderless":
                s.borderless = not s.borderless
            elif choice == "vcam":
                s.virtual_cam = not s.virtual_cam
            elif choice == "vcam_bg":
                s.vcam_bg = cycle(VCAM_BG_CHOICES, s.vcam_bg, step)
            elif choice == "headless":
                s.headless_vcam = not s.headless_vcam
            elif choice == "pose":
                s.pose_model = cycle(POSE_CHOICES, s.pose_model, step)
            elif choice == "hands":
                s.hands_mode = cycle(HANDS_CHOICES, s.hands_mode, step)
            elif choice == "face":
                s.enable_face = not s.enable_face
            elif choice == "mic":
                s.enable_mic = not s.enable_mic
            elif choice == "mirror":
                s.mirror = not s.mirror
            elif choice == "device":
                self._choose_camera_device()
            elif choice == "gpu":
                s.prefer_gpu = not s.prefer_gpu

    def _choose_camera_device(self) -> None:
        """Elige entre las cámaras físicas detectadas o una manual."""
        from curituber.capture.camera import discover_physical_cameras

        self._ui.emit_lines(["  Buscando cámaras..."])
        with self._ui.busy():
            found = discover_physical_cameras()
        options = [MenuItem("auto", "Automática (primera cámara física)", key="a")]
        for i, (dev_id, label) in enumerate(found, 1):
            dev_str = f"/dev/video{dev_id}" if isinstance(dev_id, int) else str(dev_id)
            options.append(MenuItem(f"dev:{dev_id}", f"{dev_str} — {label}", key=str(i)))
        options.append(MenuItem("manual", "Escribir índice o ruta manual", key="m"))
        options.append(MenuItem("back", "Volver", key="0"))

        choice, _ = self._ui.select(
            "Seleccionar cámara de entrada",
            options,
            header_boxes=[self._status_box()],
            cancel_value="back",
        )
        if choice in (None, "back"):
            return
        if choice == "auto":
            self.settings.device = "auto"
            self._set_status("ok", "Cámara en modo automático.")
        elif choice.startswith("dev:"):
            raw_id = choice[4:]
            self.settings.device = int(raw_id) if raw_id.isdigit() else raw_id
            self._set_status("ok", f"Cámara seleccionada: {self.settings.device}")
        elif choice == "manual":
            dev_hint = (
                "ej. auto, 0, 1 o /dev/video1"
                if self._platform.os_key == "linux"
                else "ej. auto, 0, 1"
            )
            dev = self._ui.ask_text(f"  Índice o ruta de cámara ({dev_hint}): ")
            if dev:
                self.settings.device = int(dev) if dev.isdigit() else dev

    # --- 6. Guía OBS y Cámara Virtual (Linux / Windows / macOS) -----------------------------

    def action_streaming_setup(self) -> None:
        """6. Estado de la cámara virtual y guía de OBS por sistema."""
        target_os = self._platform.os_key
        cur_val: str | None = "toggle_vcam"
        while True:
            guide = build_streaming_guide(target_os, platform_info=self._platform)
            box_lines: list[str] = []
            for ln in guide.status_lines:
                if ln.startswith("✓"):
                    box_lines.append(self._ui.ok(ln))
                elif ln.startswith("!"):
                    box_lines.append(self._ui.warn(ln))
                else:
                    box_lines.append(ln)
            box_lines.append("---")
            box_lines.extend(guide.obs_lines)
            guide_box = self._ui.render_box(guide.title, box_lines)

            s = self.settings
            options: list[MenuItem] = [
                MenuItem(
                    "toggle_vcam",
                    f"Cámara virtual en vivo : {'ACTIVADA' if s.virtual_cam else 'desactivada'}",
                    key="1",
                    hint=f"{guide.vcam_backend}",
                ),
                MenuItem(
                    "os_switch",
                    f"Ver guía para          : {OS_LABELS[target_os]}",
                    key="s",
                    hint="←/→ Linux / Windows / macOS",
                ),
                menu_section("COPIAR COMANDOS Y REGLAS"),
            ]
            copy_map: dict[str, tuple[str, str]] = {}
            for i, (label, text) in enumerate(guide.copy_actions, 2):
                val = f"copy:{i}"
                copy_map[val] = (label, text)
                options.append(MenuItem(val, label, key=str(i), hint="Enter copiar"))
            options.append(menu_section("---"))
            options.append(MenuItem("back", "Volver al menú principal", key="0"))

            choice, act = self._ui.select(
                "Guía OBS y Cámara Virtual",
                options,
                header_boxes=[guide_box],
                initial=find_index(options, cur_val),
                cancel_value="back",
                allow_left_right=True,
                footer="↑/↓ mover · Enter ejecutar/copiar · ←/→ cambiar sistema · Esc volver",
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            step = -1 if act == "LEFT" else 1
            if choice == "toggle_vcam":
                s.virtual_cam = not s.virtual_cam
                state = "activada" if s.virtual_cam else "desactivada"
                self._set_status("ok", f"Cámara virtual {state} (fondo={s.vcam_bg}).")
            elif choice == "os_switch":
                target_os = cycle(OS_ORDER, target_os, step)
            elif choice in copy_map:
                label, payload = copy_map[choice]
                ok, method = copy_to_clipboard(payload)
                if ok:
                    self._set_status("ok", f"Copiado al portapapeles ({method}).")
                else:
                    self._set_status("warn", f"No se pudo copiar ({method}).")
                if not self._ui.interactive:
                    self._ui.emit_lines([payload])
                    return

    # --- 7. Diagnóstico y modelos IA --------------------------------------------------------

    def action_tools(self) -> None:
        """Modelos de IA instalados, prueba del tracker y descargas."""
        m_dir = get_models_dir(self.models_dir)
        model_lines = []
        sam_set = set(SAM21_MODEL_KEYS)
        sam_shown = False
        for key, spec in MODEL_SPECS.items():
            if key in sam_set:
                if sam_shown:
                    continue
                sam_shown = True
                sam_paths = [m_dir / MODEL_SPECS[k].filename for k in SAM21_MODEL_KEYS]
                present = [p for p in sam_paths if p.is_file()]
                if len(present) == len(sam_paths):
                    mb = sum(p.stat().st_size for p in present) / (1024 * 1024)
                    st = self._ui.ok(f"{mb:5.1f} MB")
                else:
                    st = self._ui.warn(f" {len(present)}/{len(sam_paths)} ")
                model_lines.append(
                    f"{'sam21_tiny':<12} [{'video':<8}] {st}  {self._ui.dim('sam21_tiny/ (6 archivos)')}"
                )
                continue
            path = m_dir / spec.filename
            status = (
                self._ui.ok(f"{path.stat().st_size / (1024 * 1024):5.1f} MB")
                if path.is_file()
                else self._ui.warn("  FALTA ")
            )
            model_lines.append(
                f"{key:<12} [{spec.group:<8}] {status}  {self._ui.dim(spec.filename)}"
            )
        models_box = self._ui.render_box("Modelos locales (models/)", model_lines)
        options = [
            MenuItem("track", "Probar tracker de cámara", key="1"),
            MenuItem("download", "Descargar modelos faltantes (todos)", key="2"),
            MenuItem("download_video", "Descargar solo modelos de video", key="3", hint="SAM 2.1 + LaMa"),
            MenuItem("gpu", "Gráfica (GPU)", key="4", hint=self._gpu_menu_label()),
            MenuItem("back", "Volver", key="0"),
        ]
        choice, _ = self._ui.select(
            "Diagnóstico y modelos",
            options,
            header_boxes=[models_box],
            cancel_value="back",
        )
        if choice == "track":
            from curituber.app.track_runner import run_tracking_loop

            s = self.settings
            self._ui.emit_lines(["  Abriendo el tracker (cierra la ventana con Q o ESC)..."])
            with self._ui.busy():
                stats = run_tracking_loop(
                    device=s.device,
                    pose_variant=s.pose_model,
                    enable_face=s.enable_face,
                    hands_mode=s.hands_mode,
                    enable_mic=s.enable_mic,
                    mirror=s.mirror,
                )
            self._set_status(
                "ok",
                f"Tracker: {stats.frames} frames · {stats.avg_fps:.1f} FPS · "
                f"{stats.peak_rss_mb:.0f} MB RAM",
            )
        elif choice == "download":
            with self._ui.busy():
                ensure_models(models_dir=m_dir)
            self._set_status("ok", "Modelos verificados / descargados.")
        elif choice == "download_video":
            with self._ui.busy():
                ensure_models(keys=list(VIDEO_MODEL_KEYS), models_dir=m_dir)
            self._set_status("ok", "Modelos de video verificados / descargados.")
        elif choice == "gpu":
            self.action_gpu()
