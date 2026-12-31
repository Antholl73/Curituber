"""Pantallas de ajustes del modo en vivo: cámara y vista, y guía de OBS / cámara virtual."""

from __future__ import annotations

from curituber.app.menu_base import (
    BG_CHOICES,
    BG_LABELS,
    FRAMING_CHOICES,
    FRAMING_LABELS,
    HANDS_CHOICES,
    HANDS_LABELS,
    OS_LABELS,
    OS_ORDER,
    POSE_CHOICES,
    POSE_LABELS,
    VCAM_BG_CHOICES,
    VCAM_BG_LABELS,
    back_items,
    cycle,
    info_line,
    setting_item,
    yes_no,
)
from curituber.app.menu_gpu import GpuScreens
from curituber.app.tui import MenuItem, copy_to_clipboard, menu_section
from curituber.output.platform_setup import build_streaming_guide


class SetupScreens(GpuScreens):
    """Opciones 5 y 6 del menú principal: cámara, vista, seguimiento y streaming."""

    # --- 5. Cámara y vista ------------------------------------------------------------------

    def _camera_label(self) -> str:
        dev = self.settings.device
        return "automática" if dev == "auto" else str(dev)

    def action_configure(self) -> None:
        """5. Cámara, vista, seguimiento y cámara virtual del modo en vivo."""
        s = self.settings
        cur: str | None = "device"
        while True:
            vcam_hint = "v4l2loopback" if self._platform.os_key == "linux" else "OBS Virtual Cam"
            options = [
                menu_section("CÁMARA"),
                setting_item("device", "Cámara", self._camera_label(), key="1", hint="Enter elegir"),
                setting_item("mirror", "Espejo", yes_no(s.mirror), key="2"),
                MenuItem("track", "Probar cámara y seguimiento", key="3", hint="ventana de prueba"),
                menu_section("VISTA"),
                setting_item("framing", "Encuadre", FRAMING_LABELS.get(s.framing, s.framing), key="4"),
                setting_item("bg", "Fondo ventana", BG_LABELS.get(s.bg_mode, s.bg_mode), key="5"),
                setting_item("pip", "Cámara en esquina", yes_no(s.show_cam), key="6", hint="PIP"),
                setting_item("borderless", "Sin bordes", yes_no(s.borderless), key="7", hint="para OBS"),
                menu_section("SEGUIMIENTO"),
                setting_item("pose", "Modelo de pose", POSE_LABELS.get(s.pose_model, s.pose_model), key="8"),
                setting_item("hands", "Manos", HANDS_LABELS.get(s.hands_mode, s.hands_mode), key="9"),
                setting_item("face", "Cara", yes_no(s.enable_face), key="c"),
                setting_item("mic", "Lip-sync (mic)", yes_no(s.enable_mic), key="m"),
                menu_section("CÁMARA VIRTUAL"),
                setting_item("vcam", "Cámara virtual", yes_no(s.virtual_cam), key="v", hint=vcam_hint),
                setting_item(
                    "vcam_bg", "Fondo VCam", VCAM_BG_LABELS.get(s.vcam_bg, s.vcam_bg), key="f"
                ),
                setting_item("headless", "Solo VCam", yes_no(s.headless_vcam), key="h", hint="sin ventana"),
                *back_items(),
            ]
            context = [
                info_line(self._ui, "Avatar activo", self._active_label()),
                self._ui.dim("Estos ajustes se usan en «Avatar en vivo» y se guardan solos."),
            ]
            choice, act = self._screen("Cámara y vista", context, options, current=cur, settings=True)
            if choice in (None, "back"):
                return
            cur = choice
            step = -1 if act == "LEFT" else 1
            if choice in ("device", "track") and act != "ENTER":
                continue  # ←/→ no abre ventanas: solo cambia valores
            if choice == "device":
                self._choose_camera_device()
            elif choice == "mirror":
                s.mirror = not s.mirror
            elif choice == "track":
                self._test_tracker()
            elif choice == "framing":
                s.framing = cycle(FRAMING_CHOICES, s.framing, step)
            elif choice == "bg":
                s.bg_mode = cycle(BG_CHOICES, s.bg_mode, step)
            elif choice == "pip":
                s.show_cam = not s.show_cam
            elif choice == "borderless":
                s.borderless = not s.borderless
            elif choice == "pose":
                s.pose_model = cycle(POSE_CHOICES, s.pose_model, step)
            elif choice == "hands":
                s.hands_mode = cycle(HANDS_CHOICES, s.hands_mode, step)
            elif choice == "face":
                s.enable_face = not s.enable_face
            elif choice == "mic":
                s.enable_mic = not s.enable_mic
            elif choice == "vcam":
                s.virtual_cam = not s.virtual_cam
            elif choice == "vcam_bg":
                s.vcam_bg = cycle(VCAM_BG_CHOICES, s.vcam_bg, step)
            elif choice == "headless":
                s.headless_vcam = not s.headless_vcam

    def _test_tracker(self) -> None:
        """Abre la ventana del tracker con la cámara y los ajustes de seguimiento actuales."""
        from curituber.app.track_runner import run_tracking_loop

        s = self.settings
        self._ui.emit_lines(["  Abriendo la prueba de cámara (cierra la ventana con Q o Esc)..."])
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
            f"Prueba de cámara: {stats.frames} frames · {stats.avg_fps:.1f} FPS · "
            f"{stats.peak_rss_mb:.0f} MB RAM",
        )

    def _choose_camera_device(self) -> None:
        """Elige entre las cámaras físicas detectadas o una manual."""
        from curituber.capture.camera import discover_physical_cameras

        self._ui.emit_lines(["  Buscando cámaras..."])
        with self._ui.busy():
            found = discover_physical_cameras()
        options = [MenuItem("auto", "Automática", key="a", hint="primera cámara física")]
        for i, (dev_id, label) in enumerate(found, 1):
            dev_str = f"/dev/video{dev_id}" if isinstance(dev_id, int) else str(dev_id)
            options.append(MenuItem(f"dev:{dev_id}", f"{dev_str} — {label}", key=str(i)))
        options.append(MenuItem("manual", "Escribir índice o ruta", key="m"))
        options += back_items()

        found_txt = f"{len(found)} cámara(s) encontrada(s)" if found else "no se encontró ninguna"
        choice, _ = self._screen(
            "Elegir cámara",
            [info_line(self._ui, "Ahora", self._camera_label()), info_line(self._ui, "Detectadas", found_txt)],
            options,
        )
        if choice in (None, "back"):
            return
        if choice == "auto":
            self.settings.device = "auto"
            self._set_status("ok", "Cámara en modo automático.")
        elif choice.startswith("dev:"):
            raw_id = choice[4:]
            self.settings.device = int(raw_id) if raw_id.isdigit() else raw_id
            self._set_status("ok", f"Cámara elegida: {self.settings.device}")
        elif choice == "manual":
            dev_hint = (
                "ej. auto, 0, 1 o /dev/video1"
                if self._platform.os_key == "linux"
                else "ej. auto, 0, 1"
            )
            dev = self._ui.ask_text(f"  Índice o ruta de cámara ({dev_hint}): ")
            if dev:
                self.settings.device = int(dev) if dev.isdigit() else dev
                self._set_status("ok", f"Cámara elegida: {self.settings.device}")

    # --- 6. OBS y cámara virtual (Linux / Windows / macOS) ----------------------------------

    def action_streaming_setup(self) -> None:
        """6. Estado de la cámara virtual y guía de OBS por sistema."""
        target_os = self._platform.os_key
        cur: str | None = "toggle_vcam"
        while True:
            guide = build_streaming_guide(target_os, platform_info=self._platform)
            context: list[str] = []
            for ln in guide.status_lines:
                if ln.startswith("✓"):
                    context.append(self._ui.ok(ln))
                elif ln.startswith("!"):
                    context.append(self._ui.warn(ln))
                else:
                    context.append(ln)
            context.append("---")
            context.extend(guide.obs_lines)

            s = self.settings
            options: list[MenuItem] = [
                menu_section("CÁMARA VIRTUAL"),
                setting_item(
                    "toggle_vcam", "Cámara virtual", yes_no(s.virtual_cam), key="1", hint=guide.vcam_backend
                ),
                setting_item("os_switch", "Guía para", OS_LABELS[target_os], key="s"),
                menu_section("COPIAR COMANDOS Y REGLAS"),
            ]
            copy_map: dict[str, tuple[str, str]] = {}
            for i, (label, text) in enumerate(guide.copy_actions, 2):
                val = f"copy:{i}"
                copy_map[val] = (label, text)
                options.append(MenuItem(val, label, key=str(i) if i < 10 else None, hint="Enter copiar"))
            options += back_items()

            choice, act = self._screen(guide.title, context, options, current=cur, settings=True)
            if choice in (None, "back"):
                return
            cur = choice
            step = -1 if act == "LEFT" else 1
            if choice == "toggle_vcam":
                s.virtual_cam = not s.virtual_cam
                state = "activada" if s.virtual_cam else "desactivada"
                bg = VCAM_BG_LABELS.get(s.vcam_bg, s.vcam_bg)
                self._set_status("ok", f"Cámara virtual {state} (fondo {bg}).")
            elif choice == "os_switch":
                target_os = cycle(OS_ORDER, target_os, step)
            elif choice in copy_map:
                _label, payload = copy_map[choice]
                ok, method = copy_to_clipboard(payload)
                if ok:
                    self._set_status("ok", f"Copiado al portapapeles ({method}).")
                else:
                    self._set_status("warn", f"No se pudo copiar ({method}).")
                if not self._ui.interactive:
                    self._ui.emit_lines([payload])
                    return
