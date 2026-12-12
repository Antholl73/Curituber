"""Menú interactivo ligero en terminal con recuadros, flechas y prompts para IA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

from curituber.app.ai_prompts import AI_SHEET_PROMPTS, PromptTemplate
from curituber.app.tui import MenuItem, TerminalUI, copy_to_clipboard, wrap_lines
from curituber.assets.mannequin import ensure_default_mannequin
from curituber.assets.models import MODEL_SPECS, ensure_models, get_models_dir
from curituber.avatar.catalog import (
    CachedAvatar,
    cache_summary,
    clear_avatar_cache,
    delete_cached_avatar,
    delete_manual_points,
    import_external_glb,
    inspect_cached_avatar,
    list_cached_avatars,
)
from curituber.avatar.pipeline import (
    build_or_load_avatar,
    compute_avatar_cache_path,
    propose_points,
    store_points,
)


_BG_CHOICES = ("transparent", "green", "dark")
_FRAMING_CHOICES = ("auto", "full", "upper")
_POSE_CHOICES = ("full", "lite")
_HANDS_CHOICES = ("auto", "always", "off")


@dataclass
class MenuSettings:
    """Preferencias de sesión del menú (viven solo en memoria, sin archivos extra)."""

    active_glb: Path | None = None
    device: int | str = 0
    pose_model: str = "full"
    hands_mode: str = "auto"
    enable_face: bool = True
    enable_mic: bool = True
    bg_mode: str = "transparent"
    framing: str = "auto"
    show_cam: bool = True
    mirror: bool = True
    prefer_gpu: bool = True


def clean_user_path(raw: str) -> Path | None:
    """Limpia rutas pegadas o arrastradas a la terminal (comillas, file://, ~, espacios)."""
    text = raw.strip()
    if not text:
        return None
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    if text.startswith("file://"):
        text = unquote(text[7:])
    text = text.replace("\\ ", " ")
    return Path(text).expanduser()


def _cycle(options: tuple[str, ...], current: str, step: int = 1) -> str:
    return options[(options.index(current) + step) % len(options)]


def _kind_label(item: CachedAvatar) -> str:
    if item.is_full_body is True:
        return "cuerpo"
    if item.is_full_body is False:
        return "torso"
    return "externo"


def _face_label(has_mouth: bool) -> str:
    return "boca" if has_mouth else "sin boca"


class TerminalMenu:
    """Interfaz TUI ligera con recuadros y navegación por flechas o atajos."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        models_dir: Path | None = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        key_fn: Callable[[], str] | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.models_dir = models_dir
        self.settings = MenuSettings()
        self._ui = TerminalUI(input_fn=input_fn, output_fn=output_fn, key_fn=key_fn)
        self._status: tuple[str, str] | None = None

    def _set_status(self, level: str, text: str) -> None:
        self._status = (level, text)
        if not self._ui.interactive:
            self._ui.emit_lines([f"  {text}"])

    def _active_label(self) -> str:
        glb = self.settings.active_glb
        if glb is None:
            return "Maniquí base"
        if not glb.is_file():
            self.settings.active_glb = None
            return "Maniquí base"
        info = inspect_cached_avatar(glb, self.cache_dir)
        extras = [f"{info.size_mb:.1f} MB", _kind_label(info)]
        if info.view_count > 1:
            extras.append(f"{info.view_count} vistas")
        return f"{info.name} ({', '.join(extras)})"

    def _status_box(self) -> list[str]:
        n_av, total_mb, n_pts = cache_summary(self.cache_dir)
        s = self.settings
        pip = "sí" if s.show_cam else "no"
        lines = [
            f"{self._ui.bold('Modelo activo')} : {self._active_label()}",
            f"{self._ui.bold('Caché')}         : {n_av} avatares ({total_mb:.1f} MB)  ·  {n_pts} ajustes de puntos",
            f"{self._ui.bold('En vivo')}       : fondo={s.bg_mode} · encuadre={s.framing} · PIP={pip} · pose={s.pose_model}",
        ]
        if self._status is not None:
            lvl, msg = self._status
            tag = self._ui.ok("✓") if lvl == "ok" else self._ui.warn("!") if lvl == "warn" else self._ui.err("✗")
            lines.append("---")
            lines.append(f"{tag} {msg}")
        return self._ui.render_box("CURITUBER · Avatar 3D en tiempo real", lines)

    def _catalog_items(self, items: list[CachedAvatar]) -> list[MenuItem]:
        counts: dict[str, int] = {}
        for item in items:
            counts[item.name] = counts.get(item.name, 0) + 1
        out: list[MenuItem] = []
        for idx, item in enumerate(items, 1):
            mark = "★ " if self.settings.active_glb == item.path else ""
            label = f"{item.name} [{item.path.stem[-4:]}]" if counts[item.name] > 1 else item.name
            tags = [f"{item.size_mb:.1f} MB", _kind_label(item)]
            if item.view_count > 1:
                tags.append(f"{item.view_count}v")
            if item.has_manual_points:
                tags.append("puntos")
            if item.notes:
                tags.append(f"{len(item.notes)} aviso(s)")
            out.append(MenuItem(value=f"idx:{idx - 1}", label=f"{mark}{label}", key=str(idx), hint=" · ".join(tags)))
        return out

    def _run_points_editor(self, image: Path) -> bool:
        from curituber.app.points_editor import edit_points
        from curituber.avatar.image_source import load_reference_rgba

        self._ui.emit_lines([f"  Preparando editor de puntos para {image.name}..."])
        edited = edit_points(
            load_reference_rgba(image),
            propose_points(image, cache_dir=self.cache_dir, models_dir=self.models_dir),
        )
        if edited is None:
            self._set_status("warn", "Edición cancelada: no se modificaron los puntos.")
            return False
        store_points(image, edited, cache_dir=self.cache_dir)
        self._set_status("ok", f"Puntos guardados para {image.name}.")
        return True

    def _rebuild_image(
        self,
        image: Path,
        *,
        force: bool = False,
        force_matting: bool = False,
        previous_glb: Path | None = None,
    ) -> Path | None:
        self._ui.emit_lines([f"  Procesando {image.name} en subproceso aislado..."])
        res = build_or_load_avatar(
            image,
            cache_dir=self.cache_dir,
            models_dir=self.models_dir,
            force=force,
            force_matting=force_matting,
            prefer_gpu=self.settings.prefer_gpu,
        )
        tag = "CACHÉ" if res.cached else f"GENERADO ({res.vertex_count} verts, {res.triangle_count} tris)"
        kind = "cuerpo completo" if res.is_full_body else "solo torso"
        f_l, f_r = res.finger_counts
        fingers_txt = f" · dedos={f_l}+{f_r}" if (f_l or f_r) else ""
        face_txt = _face_label(res.has_mouth)
        summary = [
            f"Archivo : {res.glb_path.name} [{tag}]",
            f"Detalle : {kind} · {res.view_count} vista(s){fingers_txt} · {res.elapsed_s:.2f}s",
            f"Rostro  : {face_txt}",
        ]
        for note in res.notes:
            summary.append(f"Aviso   : {note}")
        self._ui.emit_lines(self._ui.render_box("Resultado de importación", summary))
        self.settings.active_glb = res.glb_path
        self._set_status("ok", f"Listo: {res.glb_path.name} ({res.view_count} vista(s){fingers_txt})")

        if (
            previous_glb is not None
            and previous_glb != res.glb_path
            and previous_glb.is_file()
            and self._ui.confirm(f"¿Eliminar la versión anterior del caché ({previous_glb.name})?", default=True)
        ):
            delete_cached_avatar(previous_glb, cache_dir=self.cache_dir)
            self._set_status("ok", f"Actualizado a {res.glb_path.name} (anterior eliminada).")
        return res.glb_path

    def action_import_image(self) -> None:
        self._ui.clear()
        self._ui.emit_lines(
            self._ui.render_box(
                "Importar imagen (1 vista o hoja de 4 vistas)",
                [
                    "Acepta PNG, JPG o WEBP (puedes arrastrar el archivo a la terminal).",
                    "Si pasas una hoja de 4 vistas sobre fondo blanco, se detectan solas.",
                ],
            )
        )
        path = clean_user_path(self._ui.ask_text("  Ruta de la imagen (Enter para volver): "))
        if path is None:
            return
        if not path.is_file():
            self._set_status("err", f"No se encontró la imagen: {path}")
            return

        if self._ui.confirm("¿Editar puntos del esqueleto antes de construir?", default=False):
            if not self._run_points_editor(path):
                return

        force_matting = self._ui.confirm("¿Forzar recorte de fondo con IS-Net?", default=False)
        cached_path = compute_avatar_cache_path(path, self.cache_dir, force_matting=force_matting)
        force = False
        if cached_path.is_file():
            force = self._ui.confirm("Ya existe en caché. ¿Reconstruir de nuevo?", default=False)

        glb = self._rebuild_image(path, force=force, force_matting=force_matting)
        if glb is not None and self._ui.confirm("¿Iniciar este avatar en vivo ahora?", default=False):
            self._launch_avatar(glb)

    def action_load_model(self) -> None:
        items = list_cached_avatars(self.cache_dir)
        options = self._catalog_items(items) + [
            MenuItem("mannequin", "Usar maniquí base", key="m", hint="integrado"),
            MenuItem("external", "Cargar archivo .glb externo desde disco", key="a"),
            MenuItem("back", "Volver al menú principal", key="0"),
        ]
        choice, _ = self._ui.select(
            "Cargar modelo .glb",
            options,
            header_boxes=[self._status_box()],
            cancel_value="back",
        )
        if choice in (None, "back"):
            return
        if choice == "mannequin":
            self.settings.active_glb = None
            self._set_status("ok", "Seleccionado: Maniquí base.")
        elif choice == "external":
            ext = clean_user_path(self._ui.ask_text("  Ruta al archivo .glb: "))
            if ext is None:
                return
            if not ext.is_file():
                self._set_status("err", f"No se encontró: {ext}")
                return
            if self._ui.confirm("¿Guardar una copia en cache/avatars/ para tenerlo listado?", default=True):
                custom_name = self._ui.ask_text(f"  Nombre en caché (Enter = '{ext.stem}'): ")
                dest = import_external_glb(ext, name=custom_name or None, cache_dir=self.cache_dir)
                self.settings.active_glb = dest
                self._set_status("ok", f"Guardado y seleccionado: {dest.name}")
            else:
                self.settings.active_glb = ext
                self._set_status("ok", f"Seleccionado (externo): {ext.name}")
        elif choice.startswith("idx:"):
            picked = items[int(choice[4:])]
            self.settings.active_glb = picked.path
            self._set_status("ok", f"Seleccionado: {picked.name}")
        else:
            self._set_status("warn", "Opción inválida.")
            return

        if self._ui.confirm("¿Iniciar este modelo en vivo ahora?", default=False):
            self._launch_avatar(self.settings.active_glb)

    def _details_box(self, item: CachedAvatar) -> list[str]:
        mtime = datetime.fromtimestamp(item.modified_ts).strftime("%Y-%m-%d %H:%M")
        f_l, f_r = item.finger_counts
        fingers_line = f"izq={f_l}, der={f_r}" if (f_l or f_r) else "sin cápsulas individuales"
        src_txt = str(item.source_image) if item.source_image else "(no registrada)"
        if item.source_image and not item.source_exists:
            src_txt += " [no encontrada]"
        lines = [
            f"Archivo       : {item.path.name}",
            f"Tamaño / Fecha: {item.size_mb:.2f} MB  ·  {mtime}",
            f"Geometría     : {item.vertices} vértices · {item.triangles} triángulos",
            f"Tipo / Vistas : {_kind_label(item)} · {item.view_count} vista(s) · dedos: {fingers_line}",
            f"Rostro        : {_face_label(item.has_mouth)}",
            f"Imagen origen : {src_txt}",
            f"Puntos a mano : {'sí' if item.has_manual_points else 'no'}",
        ]
        if item.notes:
            lines.append("---")
            for note in item.notes:
                lines.append(f"Aviso: {note}")
        return self._ui.render_box(f"Detalles · {item.name}", lines)

    def _resolve_source_image(self, item: CachedAvatar) -> Path | None:
        if item.source_exists and item.source_image is not None:
            return item.source_image
        self._ui.emit_lines(["  Este modelo en caché no tiene su imagen original accesible."])
        path = clean_user_path(self._ui.ask_text("  Ruta de la imagen original (Enter para cancelar): "))
        if path is None or not path.is_file():
            if path is not None:
                self._set_status("err", f"No se encontró la imagen: {path}")
            return None
        return path

    def action_manage_cache(self) -> None:
        while True:
            items = list_cached_avatars(self.cache_dir)
            if not items:
                self._set_status("warn", "No hay modelos guardados en cache/avatars/.")
                return
            options = self._catalog_items(items) + [
                MenuItem("clear", "Limpiar todo el caché de avatares", key="l"),
                MenuItem("back", "Volver al menú principal", key="0"),
            ]
            choice, _ = self._ui.select(
                "Modelos en caché (cache/avatars/)",
                options,
                header_boxes=[self._status_box()],
                cancel_value="back",
            )
            if choice in (None, "back"):
                return
            if choice == "clear":
                if self._ui.confirm(f"¿Eliminar los {len(items)} modelos .glb del caché?", default=False):
                    removed = clear_avatar_cache(self.cache_dir)
                    if self.settings.active_glb and not self.settings.active_glb.is_file():
                        self.settings.active_glb = None
                    self._set_status("ok", f"Se eliminaron {removed} modelos del caché.")
                return
            if not choice.startswith("idx:"):
                continue

            item = items[int(choice[4:])]
            sub_items = [
                MenuItem("use", "Usar como modelo activo", key="1"),
                MenuItem("live", "Iniciar en vivo ahora", key="2"),
                MenuItem("edit", "Editar puntos del esqueleto / manos", key="3"),
                MenuItem("rm_pts", "Quitar puntos manuales", key="4"),
                MenuItem("delete", "Eliminar este modelo del caché", key="5"),
                MenuItem("back", "Volver a la lista", key="0"),
            ]
            sub, _ = self._ui.select(
                f"Acciones para {item.name}",
                sub_items,
                header_boxes=[self._details_box(item)],
                cancel_value="back",
            )
            if sub == "use":
                self.settings.active_glb = item.path
                self._set_status("ok", f"Modelo activo: {item.name}")
            elif sub == "live":
                self.settings.active_glb = item.path
                self._launch_avatar(item.path)
            elif sub == "edit":
                src = self._resolve_source_image(item)
                if src is not None and self._run_points_editor(src):
                    if self._ui.confirm("¿Regenerar el modelo ahora?", default=True):
                        self._rebuild_image(src, previous_glb=item.path)
            elif sub == "rm_pts":
                src = self._resolve_source_image(item)
                if src is not None:
                    if delete_manual_points(src, self.cache_dir):
                        self._set_status("ok", "Puntos manuales eliminados.")
                        if self._ui.confirm("¿Regenerar con pose automática?", default=True):
                            self._rebuild_image(src, previous_glb=item.path)
                    else:
                        self._set_status("warn", "Esa imagen no tenía puntos manuales guardados.")
            elif sub == "delete":
                if self._ui.confirm(f"¿Eliminar {item.path.name}?", default=False):
                    rm_pts = item.has_manual_points and self._ui.confirm(
                        "¿Eliminar también sus puntos manuales?", default=False
                    )
                    delete_cached_avatar(item.path, delete_points=rm_pts, cache_dir=self.cache_dir)
                    if self.settings.active_glb == item.path:
                        self.settings.active_glb = None
                    self._set_status("ok", f"Eliminado: {item.path.name}")

    def action_edit_points(self) -> None:
        items = list_cached_avatars(self.cache_dir)
        options = self._catalog_items(items) + [
            MenuItem("path", "Escribir ruta de una imagen directamente", key="r"),
            MenuItem("back", "Volver al menú principal", key="0"),
        ]
        choice, _ = self._ui.select(
            "Editar puntos de referencia (cuerpo y manos)",
            options,
            header_boxes=[self._status_box()],
            cancel_value="back",
        )
        if choice in (None, "back"):
            return
        prev_glb: Path | None = None
        if choice == "path":
            src = clean_user_path(self._ui.ask_text("  Ruta de la imagen: "))
            if src is None or not src.is_file():
                if src is not None:
                    self._set_status("err", f"No se encontró la imagen: {src}")
                return
        elif choice.startswith("idx:"):
            picked = items[int(choice[4:])]
            prev_glb = picked.path
            src = self._resolve_source_image(picked)
            if src is None:
                return
        else:
            return

        if self._run_points_editor(src):
            if self._ui.confirm("¿Construir / actualizar el avatar 3D ahora?", default=True):
                self._rebuild_image(src, previous_glb=prev_glb)

    def _launch_avatar(self, glb: Path | None) -> None:
        from curituber.app.avatar_runner import run_avatar_loop

        s = self.settings
        target = glb if glb is not None else ensure_default_mannequin(self.cache_dir)
        self._ui.emit_lines([f"  Iniciando avatar 3D con {target.name} (cierra con Q o ESC para volver)..."])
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
            mirror=s.mirror,
        )
        self._set_status(
            "ok",
            f"Sesión terminada: {stats.frames} frames · {stats.avg_fps:.1f} FPS · {stats.peak_rss_mb:.0f} MB RAM",
        )

    def action_run_live(self) -> None:
        if self.settings.active_glb is None:
            items = list_cached_avatars(self.cache_dir)
            if items:
                options = self._catalog_items(items) + [
                    MenuItem("mannequin", "Iniciar con el maniquí base", key="m"),
                    MenuItem("back", "Volver", key="0"),
                ]
                choice, _ = self._ui.select(
                    "Elegir modelo para iniciar en vivo",
                    options,
                    header_boxes=[self._status_box()],
                    cancel_value="back",
                )
                if choice == "back":
                    return
                if choice and choice.startswith("idx:"):
                    self.settings.active_glb = items[int(choice[4:])].path
        self._launch_avatar(self.settings.active_glb)

    def action_configure(self) -> None:
        s = self.settings
        cur_idx = 0
        while True:
            options = [
                MenuItem("bg", f"Fondo           : {s.bg_mode}", key="1", hint="←/→ cambiar"),
                MenuItem("framing", f"Encuadre        : {s.framing}", key="2", hint="←/→ cambiar"),
                MenuItem("pip", f"Cámara PIP      : {'sí' if s.show_cam else 'no'}", key="3"),
                MenuItem("pose", f"Modelo Pose     : {s.pose_model}", key="4"),
                MenuItem("hands", f"Tracking manos  : {s.hands_mode}", key="5"),
                MenuItem("face", f"Tracking cara   : {'sí' if s.enable_face else 'no'}", key="6"),
                MenuItem("mic", f"Lip-sync mic    : {'sí' if s.enable_mic else 'no'}", key="7"),
                MenuItem("mirror", f"Espejo cámara   : {'sí' if s.mirror else 'no'}", key="8"),
                MenuItem("device", f"Cámara (device) : {s.device}", key="9"),
                MenuItem("gpu", f"GPU al importar : {'sí (auto)' if s.prefer_gpu else 'solo CPU'}", key="g"),
                MenuItem("back", "Volver al menú principal", key="0"),
            ]
            choice, act = self._ui.select(
                "Configuración de cámara y vista en vivo",
                options,
                header_boxes=[self._status_box()],
                initial=cur_idx,
                cancel_value="back",
                allow_left_right=True,
                footer="↑/↓ mover · Enter o ←/→ cambiar · Esc volver",
            )
            if choice in (None, "back"):
                return
            step = -1 if act == "LEFT" else 1
            for idx, opt in enumerate(options):
                if opt.value == choice:
                    cur_idx = idx
                    break
            if choice == "bg":
                s.bg_mode = _cycle(_BG_CHOICES, s.bg_mode, step)
            elif choice == "framing":
                s.framing = _cycle(_FRAMING_CHOICES, s.framing, step)
            elif choice == "pip":
                s.show_cam = not s.show_cam
            elif choice == "pose":
                s.pose_model = _cycle(_POSE_CHOICES, s.pose_model, step)
            elif choice == "hands":
                s.hands_mode = _cycle(_HANDS_CHOICES, s.hands_mode, step)
            elif choice == "face":
                s.enable_face = not s.enable_face
            elif choice == "mic":
                s.enable_mic = not s.enable_mic
            elif choice == "mirror":
                s.mirror = not s.mirror
            elif choice == "device":
                dev = self._ui.ask_text("  Índice o ruta de cámara (ej. 0 o /dev/video0): ")
                if dev:
                    s.device = int(dev) if dev.isdigit() else dev
            elif choice == "gpu":
                s.prefer_gpu = not s.prefer_gpu

    def action_tools(self) -> None:
        m_dir = get_models_dir(self.models_dir)
        model_lines = []
        for key, spec in MODEL_SPECS.items():
            path = m_dir / spec.filename
            status = (
                self._ui.ok(f"{path.stat().st_size / (1024 * 1024):5.1f} MB")
                if path.is_file()
                else self._ui.warn("  FALTA ")
            )
            model_lines.append(f"{key:<12} [{spec.group:<8}] {status}  {self._ui.dim(spec.filename)}")
        models_box = self._ui.render_box("Modelos locales de IA (models/)", model_lines)
        options = [
            MenuItem("track", "Probar solo tracker de cámara (Hito 1)", key="1"),
            MenuItem("download", "Descargar modelos faltantes", key="2"),
            MenuItem("back", "Volver al menú principal", key="0"),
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
                f"Tracker: {stats.frames} frames · {stats.avg_fps:.1f} FPS · {stats.peak_rss_mb:.0f} MB RAM",
            )
        elif choice == "download":
            ensure_models(models_dir=m_dir)
            self._set_status("ok", "Modelos verificados / descargados.")

    def action_ai_prompts(self) -> None:
        """Muestra prompts listos para generar hojas 4 vistas y los copia al portapapeles."""
        by_key: dict[str, PromptTemplate] = {p.key: p for p in AI_SHEET_PROMPTS}
        cur_idx = 0
        last_prompt = AI_SHEET_PROMPTS[0]
        while True:
            options = [
                MenuItem(p.key, p.title, key=str(i), hint="Enter copiar")
                for i, p in enumerate(AI_SHEET_PROMPTS, 1)
            ] + [
                MenuItem("plain", "Mostrar prompt seleccionado en texto plano (sin recuadro)", key="t"),
                MenuItem("back", "Volver al menú principal", key="0"),
            ]

            def _preview(selected: MenuItem, width: int) -> list[str]:
                tpl = by_key.get(selected.value, last_prompt)
                inner = max(24, width - 4)
                body = [self._ui.dim(tpl.summary), "---", *wrap_lines(tpl.text, inner)]
                return self._ui.render_box(
                    "Vista previa · adjunta tu imagen en la IA y pega este prompt",
                    body,
                    width=width,
                )

            choice, _ = self._ui.select(
                "Prompt para IA (hoja de 4 vistas lista para Curituber)",
                options,
                header_boxes=[self._status_box()],
                preview_fn=_preview,
                initial=cur_idx,
                cancel_value="back",
                footer="↑/↓ ver plantilla · Enter copiar al portapapeles · [t] texto plano · Esc volver",
            )
            if choice in (None, "back"):
                return
            for idx, opt in enumerate(options):
                if opt.value == choice:
                    cur_idx = idx
                    break
            if choice in by_key:
                last_prompt = by_key[choice]
                ok, method = copy_to_clipboard(last_prompt.text)
                if ok:
                    self._set_status("ok", f"Prompt copiado al portapapeles ({method}).")
                else:
                    self._set_status("warn", f"No se pudo copiar automáticamente ({method}); usa [t].")
                if not self._ui.interactive:
                    self._ui.emit_lines([last_prompt.text])
                    return
            elif choice == "plain":
                self._ui.clear()
                self._ui.emit_lines([
                    f"--- {last_prompt.title} ---",
                    "",
                    last_prompt.text,
                    "",
                ])
                self._ui.pause("Selecciona o pulsa Enter para volver...")

    def run(self) -> int:
        actions: dict[str, Callable[[], None]] = {
            "import": self.action_import_image,
            "load": self.action_load_model,
            "cache": self.action_manage_cache,
            "points": self.action_edit_points,
            "live": self.action_run_live,
            "config": self.action_configure,
            "tools": self.action_tools,
            "prompts": self.action_ai_prompts,
        }
        main_items = [
            MenuItem("import", "Importar imagen", key="1", hint="1 vista o hoja de 4 vistas"),
            MenuItem("load", "Cargar modelo .glb", key="2", hint="caché, externo o maniquí"),
            MenuItem("cache", "Gestionar modelos en caché", key="3", hint="detalles, editar, eliminar"),
            MenuItem("points", "Editar puntos de referencia", key="4", hint="cuerpo y manos (11 pts)"),
            MenuItem("live", "Usar modelo en vivo", key="5", hint="iniciar avatar 3D"),
            MenuItem("config", "Configurar cámara y vista", key="6", hint="fondo, encuadre, PIP, pose"),
            MenuItem("tools", "Diagnóstico y modelos IA", key="7", hint="tracker Hito 1 / descargas"),
            MenuItem("prompts", "Prompt para IA (hoja 4 vistas)", key="8", hint="copiar al portapapeles"),
            MenuItem("exit", "Salir", key="0"),
        ]
        cur_idx = 0
        while True:
            choice, _ = self._ui.select(
                "Menú principal",
                main_items,
                header_boxes=[self._status_box()],
                initial=cur_idx,
                cancel_value="exit" if self._ui.interactive else None,
                footer="↑/↓ mover · Enter elegir · 0-8 atajo · Esc salir",
                prompt_text="  Opción [0-8]: ",
            )
            if choice in ("exit", "q", "salir"):
                self._ui.clear()
                self._ui.emit_lines(["  Hasta luego."])
                return 0
            if choice is None:
                continue
            for idx, it in enumerate(main_items):
                if it.value == choice:
                    cur_idx = idx
                    break
            action = actions.get(choice)
            if action is None:
                self._set_status("warn", "Opción no reconocida.")
                continue
            try:
                action()
            except Exception as exc:
                self._set_status("err", f"Error: {exc}")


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
