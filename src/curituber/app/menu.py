"""Menú interactivo ligero en terminal (Linux, Windows y macOS) con secciones y flechas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
from urllib.parse import unquote

from curituber.app.ai_prompts import AI_SHEET_PROMPTS, PromptTemplate
from curituber.app.tui import (
    MenuItem,
    TerminalUI,
    copy_to_clipboard,
    menu_section,
    wrap_lines,
)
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
from curituber.output.platform_setup import (
    PlatformInfo,
    build_streaming_guide,
    detect_platform,
)


_BG_CHOICES = ("transparent", "green", "dark")
_VCAM_BG_CHOICES = ("green", "dark", "blue")
_FRAMING_CHOICES = ("auto", "stream", "upper", "full")
_FRAMING_LABELS = {
    "auto": "auto",
    "stream": "stream (abdomen arriba)",
    "upper": "upper (medio cuerpo)",
    "full": "full (cuerpo entero)",
}
_POSE_CHOICES = ("full", "lite")
_HANDS_CHOICES = ("auto", "always", "off")
_OS_ORDER = ("linux", "windows", "macos")
_OS_LABELS = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}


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
    """Limpia rutas pegadas o arrastradas (comillas, file://, ~, espacios en Unix/Win/macOS)."""
    text = raw.strip()
    if not text:
        return None
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    if text.startswith("file://"):
        text = unquote(text[7:])
        # En Windows file:///C:/... deja una barra inicial antes de la unidad.
        if len(text) >= 3 and text[0] == "/" and text[2] == ":":
            text = text[1:]
    if not sys.platform.startswith("win"):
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


def _find_index(items: list[MenuItem], value: str | None, fallback: int = 0) -> int:
    if value is None:
        return fallback
    for idx, it in enumerate(items):
        if it.selectable and it.value == value:
            return idx
    return fallback


class TerminalMenu:
    """Interfaz TUI organizada por secciones con soporte Linux, Windows y macOS."""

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
        extras = [_kind_label(info)]
        if info.view_count > 1:
            extras.append(f"{info.view_count} vistas")
        return f"{info.name} ({', '.join(extras)})"

    def _status_box(self) -> list[str]:
        n_av, total_mb, _ = cache_summary(self.cache_dir)
        s = self.settings
        pip = "sí" if s.show_cam else "no"
        vcam_tag = f" · VCam={s.vcam_bg}" if s.virtual_cam else ""
        lines = [
            f"{self._ui.bold('Avatar activo')} : {self._active_label()}",
            f"{self._ui.bold('En vivo')}       : encuadre={s.framing} · fondo={s.bg_mode} · PIP={pip}{vcam_tag}",
            f"{self._ui.bold('Sistema')}       : {self._platform.os_label} · caché={n_av} ({total_mb:.1f} MB)",
        ]
        if self._status is not None:
            lvl, msg = self._status
            tag = (
                self._ui.ok("✓")
                if lvl == "ok"
                else self._ui.warn("!")
                if lvl == "warn"
                else self._ui.err("✗")
            )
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
            out.append(
                MenuItem(value=f"idx:{idx - 1}", label=f"{mark}{label}", key=str(idx), hint=" · ".join(tags))
            )
        return out

    def _run_points_editor(self, image: Path) -> bool:
        from curituber.app.points_editor import edit_points
        from curituber.avatar.image_source import load_reference_rgba

        self._ui.clear()
        self._ui.emit_lines(
            self._ui.render_box(
                "Editor de puntos de referencia",
                [
                    f"Imagen: {image.name}",
                    "Detectando postura inicial y abriendo la ventana del editor...",
                    "En la ventana pulsa [M] para alternar Cuerpo / Manos / Cara (boca).",
                ],
            )
        )
        edited = edit_points(
            load_reference_rgba(image),
            propose_points(image, cache_dir=self.cache_dir, models_dir=self.models_dir),
        )
        if edited is None:
            self._set_status("warn", "Edición de puntos cancelada.")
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
        self._ui.emit_lines([f"  Construyendo avatar 3D desde {image.name}..."])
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
        summary = [
            f"Archivo : {res.glb_path.name} [{tag}]",
            f"Detalle : {kind} · {res.view_count} vista(s){fingers_txt} · {res.elapsed_s:.2f}s",
            f"Rostro  : {_face_label(res.has_mouth)}",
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
            and self._ui.confirm(
                f"¿Eliminar la versión anterior del caché ({previous_glb.name})?", default=True
            )
        ):
            delete_cached_avatar(previous_glb, cache_dir=self.cache_dir)
            self._set_status("ok", f"Actualizado a {res.glb_path.name} (anterior eliminada).")
        return res.glb_path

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
        return self._ui.render_box(f"Avatar · {item.name}", lines)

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

    def _launch_avatar(self, glb: Path | None) -> None:
        from curituber.app.avatar_runner import run_avatar_loop

        s = self.settings
        target = glb if glb is not None else ensure_default_mannequin(self.cache_dir)
        headless = s.virtual_cam and s.headless_vcam
        hint = "Ctrl+C para detener" if headless else "cierra con Q o ESC para volver"
        self._ui.emit_lines([f"  Iniciando avatar 3D con {target.name} ({hint})..."])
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
            f"Sesión terminada: {stats.frames} frames · {stats.avg_fps:.1f} FPS · {stats.peak_rss_mb:.0f} MB RAM",
        )

    # --- 1. En vivo -------------------------------------------------------------------------

    def action_run_live(self) -> None:
        if self.settings.active_glb is None:
            items = list_cached_avatars(self.cache_dir)
            if items:
                options = self._catalog_items(items) + [
                    menu_section("---"),
                    MenuItem("mannequin", "Iniciar con el maniquí base", key="m"),
                    MenuItem("back", "Volver", key="0"),
                ]
                choice, _ = self._ui.select(
                    "Elegir avatar para iniciar en vivo",
                    options,
                    header_boxes=[self._status_box()],
                    cancel_value="back",
                )
                if choice in (None, "back"):
                    return
                if choice.startswith("idx:"):
                    self.settings.active_glb = items[int(choice[4:])].path
        self._launch_avatar(self.settings.active_glb)

    # --- 2. Mis avatares (elegir, editar puntos, reconstruir, eliminar) ---------------------

    def action_my_avatars(self) -> None:
        while True:
            items = list_cached_avatars(self.cache_dir)
            options: list[MenuItem] = []
            if items:
                options.append(menu_section("GUARDADOS EN CACHÉ"))
                options.extend(self._catalog_items(items))
                options.append(menu_section("---"))
            options.append(
                MenuItem(
                    "mannequin",
                    f"{'★ ' if self.settings.active_glb is None else ''}Maniquí base",
                    key="m",
                    hint="integrado",
                )
            )
            if items:
                options.append(MenuItem("clear", "Limpiar todo el caché", key="l"))
            options.append(MenuItem("back", "Volver al menú principal", key="0"))

            choice, _ = self._ui.select(
                "Mis avatares",
                options,
                header_boxes=[self._status_box()],
                cancel_value="back",
            )
            if choice in (None, "back"):
                return
            if choice == "mannequin":
                self.settings.active_glb = None
                self._set_status("ok", "Avatar activo: Maniquí base.")
                if self._ui.confirm("¿Iniciar el maniquí en vivo ahora?", default=False):
                    self._launch_avatar(None)
                continue
            if choice == "clear":
                if self._ui.confirm(f"¿Eliminar los {len(items)} modelos .glb del caché?", default=False):
                    removed = clear_avatar_cache(self.cache_dir)
                    if self.settings.active_glb and not self.settings.active_glb.is_file():
                        self.settings.active_glb = None
                    self._set_status("ok", f"Se eliminaron {removed} modelos del caché.")
                continue
            if not choice.startswith("idx:"):
                continue
            self._avatar_actions(items[int(choice[4:])])

    def _avatar_actions(self, item: CachedAvatar) -> None:
        sub_items = [
            MenuItem("live", "Iniciar en vivo ahora", key="1"),
            MenuItem("use", "Dejar como avatar activo", key="2"),
            menu_section("---"),
            MenuItem("edit", "Editar puntos (cuerpo / manos / boca)", key="3"),
            MenuItem("rm_pts", "Quitar puntos manuales", key="4"),
            MenuItem("rebuild", "Reconstruir desde la imagen", key="5"),
            MenuItem("delete", "Eliminar del caché", key="6"),
            menu_section("---"),
            MenuItem("back", "Volver a Mis avatares", key="0"),
        ]
        act, _ = self._ui.select(
            f"Acciones para {item.name}",
            sub_items,
            header_boxes=[self._details_box(item)],
            cancel_value="back",
        )
        if act in (None, "back"):
            return
        if act == "live":
            self.settings.active_glb = item.path
            self._launch_avatar(item.path)
        elif act == "use":
            self.settings.active_glb = item.path
            self._set_status("ok", f"Avatar activo: {item.name}")
        elif act == "edit":
            src = self._resolve_source_image(item)
            if src is not None and self._run_points_editor(src):
                if self._ui.confirm("¿Reconstruir el avatar con los nuevos puntos ahora?", default=True):
                    self._rebuild_image(src, previous_glb=item.path)
        elif act == "rm_pts":
            src = self._resolve_source_image(item)
            if src is not None:
                if delete_manual_points(src, self.cache_dir):
                    self._set_status("ok", "Puntos manuales eliminados.")
                    if self._ui.confirm("¿Reconstruir usando detección automática?", default=True):
                        self._rebuild_image(src, previous_glb=item.path)
                else:
                    self._set_status("warn", "Este modelo no tenía puntos manuales guardados.")
        elif act == "rebuild":
            src = self._resolve_source_image(item)
            if src is not None:
                self._rebuild_image(src, force=True, previous_glb=item.path)
        elif act == "delete":
            if self._ui.confirm(f"¿Eliminar {item.path.name} del caché?", default=False):
                rm_pts = item.has_manual_points and self._ui.confirm(
                    "¿Eliminar también sus puntos manuales?", default=False
                )
                delete_cached_avatar(item.path, delete_points=rm_pts, cache_dir=self.cache_dir)
                if self.settings.active_glb == item.path:
                    self.settings.active_glb = None
                self._set_status("ok", f"Eliminado: {item.path.name}")

    # --- 3. Importar nuevo personaje (imagen / hoja 4 vistas / .glb externo) ----------------

    def action_import(self) -> None:
        options = [
            MenuItem(
                "image",
                "Desde imagen o hoja de 4 vistas",
                key="1",
                hint="PNG, JPG o WEBP",
            ),
            MenuItem(
                "glb",
                "Desde archivo .glb externo",
                key="2",
                hint="modelo 3D ya riggeado",
            ),
            MenuItem("back", "Volver al menú principal", key="0"),
        ]
        choice, _ = self._ui.select(
            "Importar nuevo personaje",
            options,
            header_boxes=[self._status_box()],
            cancel_value="back",
        )
        if choice == "image":
            self._import_image_flow()
        elif choice == "glb":
            self._import_external_glb_flow()

    def _import_image_flow(self) -> None:
        self._ui.clear()
        self._ui.emit_lines(
            self._ui.render_box(
                "Importar imagen o hoja de 4 vistas",
                [
                    "Pega la ruta o arrastra el archivo a la terminal (PNG, JPG o WEBP).",
                    "Si pasas una hoja de 4 vistas sobre fondo liso, se separan solas.",
                ],
            )
        )
        path = clean_user_path(self._ui.ask_text("  Ruta de la imagen (Enter para volver): "))
        if path is None:
            return
        if not path.is_file():
            self._set_status("err", f"No se encontró la imagen: {path}")
            return

        if self._ui.confirm("¿Editar puntos de referencia antes de construir?", default=False):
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

    def _import_external_glb_flow(self) -> None:
        ext = clean_user_path(self._ui.ask_text("  Ruta al archivo .glb (Enter para volver): "))
        if ext is None:
            return
        if not ext.is_file():
            self._set_status("err", f"No se encontró: {ext}")
            return
        if self._ui.confirm("¿Guardar una copia en caché para tenerlo en Mis avatares?", default=True):
            custom_name = self._ui.ask_text(f"  Nombre en caché (Enter = '{ext.stem}'): ")
            dest = import_external_glb(ext, name=custom_name or None, cache_dir=self.cache_dir)
            self.settings.active_glb = dest
            self._set_status("ok", f"Guardado y activado: {dest.name}")
        else:
            self.settings.active_glb = ext
            self._set_status("ok", f"Activado (externo): {ext.name}")
        if self._ui.confirm("¿Iniciar este modelo en vivo ahora?", default=False):
            self._launch_avatar(self.settings.active_glb)

    # --- 4. Prompts para IA -----------------------------------------------------------------

    def action_ai_prompts(self) -> None:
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
                "Prompts para crear hojas de 4 vistas con IA",
                options,
                header_boxes=[self._status_box()],
                preview_fn=_preview,
                initial=_find_index(options, cur_val),
                cancel_value="back",
                footer="↑/↓ ver plantilla · Enter copiar al portapapeles · [t] texto plano · Esc volver",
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
                    self._set_status("warn", f"No se pudo copiar automáticamente ({method}); usa [t].")
                if not self._ui.interactive:
                    self._ui.emit_lines([last_prompt.text])
                    return
            elif choice == "plain":
                self._ui.clear()
                self._ui.emit_lines([f"--- {last_prompt.title} ---", "", last_prompt.text, ""])
                self._ui.pause("Selecciona o pulsa Enter para volver...")

    # --- 5. Configurar cámara y vista -------------------------------------------------------

    def action_configure(self) -> None:
        s = self.settings
        cur_val: str | None = "framing"
        while True:
            vcam_hint = "v4l2loopback" if self._platform.os_key == "linux" else "OBS Virtual Cam"
            options = [
                menu_section("VISTA Y ENCUADRE"),
                MenuItem(
                    "framing",
                    f"Encuadre        : {_FRAMING_LABELS.get(s.framing, s.framing)}",
                    key="1",
                    hint="←/→ cambiar",
                ),
                MenuItem("bg", f"Fondo ventana   : {s.bg_mode}", key="2", hint="←/→ cambiar"),
                MenuItem("pip", f"Cámara PIP      : {'sí' if s.show_cam else 'no'}", key="3"),
                MenuItem("borderless", f"Sin bordes (OBS): {'sí' if s.borderless else 'no'}", key="4"),
                menu_section("CÁMARA VIRTUAL"),
                MenuItem(
                    "vcam",
                    f"Cámara virtual  : {'sí' if s.virtual_cam else 'no'}",
                    key="v",
                    hint=vcam_hint,
                ),
                MenuItem("vcam_bg", f"Fondo VCam      : {s.vcam_bg}", key="o", hint="←/→ cambiar"),
                MenuItem(
                    "headless",
                    f"Solo VCam (sin ventana): {'sí' if s.headless_vcam else 'no'}",
                    key="h",
                ),
                menu_section("TRACKING Y HARDWARE"),
                MenuItem("pose", f"Modelo Pose     : {s.pose_model}", key="5", hint="←/→ cambiar"),
                MenuItem("hands", f"Tracking manos  : {s.hands_mode}", key="6", hint="←/→ cambiar"),
                MenuItem("face", f"Tracking cara   : {'sí' if s.enable_face else 'no'}", key="7"),
                MenuItem("mic", f"Lip-sync mic    : {'sí' if s.enable_mic else 'no'}", key="8"),
                MenuItem("mirror", f"Espejo cámara   : {'sí' if s.mirror else 'no'}", key="9"),
                MenuItem("device", f"Cámara (device) : {s.device}", key="d"),
                MenuItem("gpu", f"GPU al importar : {'sí (auto)' if s.prefer_gpu else 'solo CPU'}", key="g"),
                menu_section("---"),
                MenuItem("back", "Volver al menú principal", key="0"),
            ]
            choice, act = self._ui.select(
                "Configuración de cámara, vista y streaming",
                options,
                header_boxes=[self._status_box()],
                initial=_find_index(options, cur_val),
                cancel_value="back",
                allow_left_right=True,
                footer="↑/↓ mover · Enter o ←/→ cambiar · Esc volver",
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            step = -1 if act == "LEFT" else 1
            if choice == "framing":
                s.framing = _cycle(_FRAMING_CHOICES, s.framing, step)
            elif choice == "bg":
                s.bg_mode = _cycle(_BG_CHOICES, s.bg_mode, step)
            elif choice == "pip":
                s.show_cam = not s.show_cam
            elif choice == "borderless":
                s.borderless = not s.borderless
            elif choice == "vcam":
                s.virtual_cam = not s.virtual_cam
            elif choice == "vcam_bg":
                s.vcam_bg = _cycle(_VCAM_BG_CHOICES, s.vcam_bg, step)
            elif choice == "headless":
                s.headless_vcam = not s.headless_vcam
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
                self._choose_camera_device()
            elif choice == "gpu":
                s.prefer_gpu = not s.prefer_gpu

    def _choose_camera_device(self) -> None:
        from curituber.capture.camera import discover_physical_cameras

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
            dev_hint = "ej. auto, 0, 1 o /dev/video1" if self._platform.os_key == "linux" else "ej. auto, 0, 1"
            dev = self._ui.ask_text(f"  Índice o ruta de cámara ({dev_hint}): ")
            if dev:
                self.settings.device = int(dev) if dev.isdigit() else dev

    # --- 6. Guía OBS y Cámara Virtual (Linux / Windows / macOS) -----------------------------

    def action_streaming_setup(self) -> None:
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
                    f"Ver guía para          : {_OS_LABELS[target_os]}",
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
                initial=_find_index(options, cur_val),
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
                target_os = _cycle(_OS_ORDER, target_os, step)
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
            MenuItem("track", "Probar solo tracker de cámara (diagnóstico)", key="1"),
            MenuItem("download", "Descargar modelos faltantes", key="2"),
            MenuItem("back", "Volver al menú principal", key="0"),
        ]
        choice, _ = self._ui.select(
            "Diagnóstico y modelos IA",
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

    # --- Bucle principal --------------------------------------------------------------------

    def run(self) -> int:
        actions: dict[str, Callable[[], None]] = {
            "live": self.action_run_live,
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
            av_hint = f"{n_av} guardado(s) · elegir, puntos, borrar" if n_av else "maniquí base / caché vacío"
            main_items = [
                menu_section("EN VIVO"),
                MenuItem("live", "Iniciar avatar en vivo", key="1", hint="lanzar seguimiento 3D ahora"),
                menu_section("MIS AVATARES"),
                MenuItem("avatars", "Mis avatares", key="2", hint=av_hint),
                MenuItem("import", "Importar nuevo personaje", key="3", hint="imagen, hoja 4 vistas o .glb"),
                MenuItem("prompts", "Prompts para hojas IA", key="4", hint="copiar plantilla al portapapeles"),
                menu_section("AJUSTES Y STREAMING"),
                MenuItem("config", "Configurar cámara y vista", key="5", hint="encuadre, fondo, VCam, PIP, pose"),
                MenuItem("stream", "Guía OBS y Cámara Virtual", key="6", hint="Linux / Windows / macOS"),
                MenuItem("tools", "Diagnóstico y modelos IA", key="7", hint="probar cámara y descargas"),
                menu_section("---"),
                MenuItem("exit", "Salir", key="0"),
            ]
            choice, _ = self._ui.select(
                "Menú principal",
                main_items,
                header_boxes=[self._status_box()],
                initial=_find_index(main_items, cur_val),
                cancel_value="exit" if self._ui.interactive else None,
                footer="↑/↓ mover · Enter elegir · 0-7 atajo · Esc salir",
                prompt_text="  Opción [0-7]: ",
            )
            if choice in ("exit", "q", "salir"):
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
