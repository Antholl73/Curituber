"""Menú interactivo ligero en terminal para importar, gestionar y lanzar avatares 3D."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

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


def _cycle(options: tuple[str, ...], current: str) -> str:
    return options[(options.index(current) + 1) % len(options)]


def _kind_label(item: CachedAvatar) -> str:
    if item.is_full_body is True:
        return "cuerpo"
    if item.is_full_body is False:
        return "torso"
    return "externo"


class TerminalMenu:
    """Interfaz de texto pura sobre los módulos existentes de Curituber."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        models_dir: Path | None = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self.cache_dir = cache_dir
        self.models_dir = models_dir
        self.settings = MenuSettings()
        self._input = input_fn
        self._out = output_fn

    def _ask(self, prompt: str) -> str:
        try:
            return self._input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            self._out("")
            return ""

    def _confirm(self, prompt: str, *, default: bool = False) -> bool:
        hint = "[S/n]" if default else "[s/N]"
        ans = self._ask(f"{prompt} {hint}: ").lower()
        if not ans:
            return default
        return ans in ("s", "si", "sí", "y", "yes")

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

    def _print_header(self) -> None:
        n_av, total_mb, n_pts = cache_summary(self.cache_dir)
        s = self.settings
        pip = "sí" if s.show_cam else "no"
        self._out("\n" + "=" * 62)
        self._out("  CURITUBER — Menú ligero en terminal")
        self._out("=" * 62)
        self._out(f"  Modelo activo : {self._active_label()}")
        self._out(f"  Caché         : {n_av} avatares ({total_mb:.1f} MB) | {n_pts} ajustes de puntos")
        self._out(
            f"  En vivo       : fondo={s.bg_mode} | encuadre={s.framing} | "
            f"PIP={pip} | pose={s.pose_model}"
        )
        self._out("-" * 62)
        self._out("  1. Importar imagen (crear avatar 3D desde 1 imagen o varias vistas)")
        self._out("  2. Cargar modelo .glb (del caché, archivo externo o maniquí)")
        self._out("  3. Ver y gestionar modelos en caché (detalles, editar, quitar)")
        self._out("  4. Editar puntos de referencia del esqueleto")
        self._out("  5. Usar modelo en vivo (iniciar avatar 3D)")
        self._out("  6. Configurar opciones de cámara y vista en vivo")
        self._out("  7. Diagnóstico de tracking y modelos de IA")
        self._out("  0. Salir")
        self._out("-" * 62)

    def _print_catalog(self, items: list[CachedAvatar]) -> None:
        if not items:
            self._out("  (No hay modelos guardados en cache/avatars/)")
            return
        counts: dict[str, int] = {}
        for item in items:
            counts[item.name] = counts.get(item.name, 0) + 1
        for idx, item in enumerate(items, 1):
            mark = "*" if self.settings.active_glb == item.path else " "
            label = f"{item.name} [{item.path.stem[-4:]}]" if counts[item.name] > 1 else item.name
            pts_tag = " | puntos:sí" if item.has_manual_points else ""
            views_tag = f" | {item.view_count}v" if item.view_count > 1 else ""
            n_notes = len(item.notes)
            notes_tag = (
                f" | {n_notes} aviso" if n_notes == 1 else f" | {n_notes} avisos" if n_notes > 1 else ""
            )
            self._out(
                f"  {mark}[{idx:2d}] {label:<24} {item.size_mb:5.1f} MB | "
                f"{_kind_label(item):<7}{views_tag}{pts_tag}{notes_tag}"
            )

    def _pick_cached_index(self, items: list[CachedAvatar], prompt: str) -> CachedAvatar | None:
        raw = self._ask(prompt)
        if not raw:
            return None
        if not raw.isdigit():
            self._out("  Número inválido.")
            return None
        idx = int(raw)
        if not 1 <= idx <= len(items):
            self._out("  Selección fuera de rango.")
            return None
        return items[idx - 1]

    def _run_points_editor(self, image: Path) -> bool:
        from curituber.app.points_editor import edit_points
        from curituber.avatar.image_source import load_reference_rgba

        self._out(f"  Preparando editor de puntos para {image.name}...")
        edited = edit_points(
            load_reference_rgba(image),
            propose_points(image, cache_dir=self.cache_dir, models_dir=self.models_dir),
        )
        if edited is None:
            self._out("  Edición cancelada: no se modificaron los puntos.")
            return False
        store_points(image, edited, cache_dir=self.cache_dir)
        self._out("  Puntos guardados en cache/points/.")
        return True

    def _rebuild_image(
        self,
        image: Path,
        *,
        force: bool = False,
        force_matting: bool = False,
        previous_glb: Path | None = None,
    ) -> Path | None:
        self._out(f"  Procesando {image.name} en subproceso aislado...")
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
        fingers_txt = f" | dedos={f_l}+{f_r}" if (f_l or f_r) else ""
        self._out(
            f"  Listo [{tag}] -> {res.glb_path.name} | {kind} | "
            f"{res.view_count} vista(s){fingers_txt} | {res.elapsed_s:.2f}s"
        )
        for note in res.notes:
            self._out(f"  Aviso: {note}")
        self.settings.active_glb = res.glb_path
        if (
            previous_glb is not None
            and previous_glb != res.glb_path
            and previous_glb.is_file()
            and self._confirm(f"  ¿Eliminar la versión anterior del caché ({previous_glb.name})?", default=True)
        ):
            delete_cached_avatar(previous_glb, cache_dir=self.cache_dir)
            self._out(f"  Versión anterior eliminada: {previous_glb.name}")
        return res.glb_path

    def action_import_image(self) -> None:
        self._out("\n--- Importar imagen (PNG / JPG / WEBP o hoja de vistas) ---")
        path = clean_user_path(self._ask("  Ruta de la imagen (Enter para volver): "))
        if path is None:
            return
        if not path.is_file():
            self._out(f"  No se encontró la imagen: {path}")
            return

        if self._confirm("  ¿Editar puntos del esqueleto antes de construir?", default=False):
            if not self._run_points_editor(path):
                return

        force_matting = self._confirm("  ¿Forzar recorte de fondo con IS-Net?", default=False)
        cached_path = compute_avatar_cache_path(
            path, self.cache_dir, force_matting=force_matting
        )
        force = False
        if cached_path.is_file():
            force = self._confirm("  Ya existe en caché. ¿Reconstruir de nuevo?", default=False)

        glb = self._rebuild_image(path, force=force, force_matting=force_matting)
        if glb is not None and self._confirm("  ¿Iniciar este avatar en vivo ahora?", default=False):
            self._launch_avatar(glb)

    def action_load_model(self) -> None:
        self._out("\n--- Cargar modelo .glb ---")
        items = list_cached_avatars(self.cache_dir)
        self._print_catalog(items)
        self._out("  [m] Usar maniquí base")
        self._out("  [a] Cargar archivo .glb externo desde disco")
        choice = self._ask("  Elige número, [m], [a] o Enter para volver: ").lower()
        if not choice:
            return
        if choice == "m":
            self.settings.active_glb = None
            self._out("  Seleccionado: Maniquí base.")
        elif choice == "a":
            ext = clean_user_path(self._ask("  Ruta al archivo .glb: "))
            if ext is None:
                return
            if not ext.is_file():
                self._out(f"  No se encontró: {ext}")
                return
            if self._confirm("  ¿Guardar una copia en cache/avatars/ para tenerlo listado?", default=True):
                custom_name = self._ask(f"  Nombre en caché (Enter = '{ext.stem}'): ")
                dest = import_external_glb(ext, name=custom_name or None, cache_dir=self.cache_dir)
                self.settings.active_glb = dest
                self._out(f"  Guardado y seleccionado: {dest.name}")
            else:
                self.settings.active_glb = ext
                self._out(f"  Seleccionado (externo): {ext}")
        elif choice.isdigit() and 1 <= int(choice) <= len(items):
            picked = items[int(choice) - 1]
            self.settings.active_glb = picked.path
            self._out(f"  Seleccionado: {picked.name} ({picked.path.name})")
        else:
            self._out("  Opción inválida.")
            return

        if self._confirm("  ¿Iniciar este modelo en vivo ahora?", default=False):
            self._launch_avatar(self.settings.active_glb)

    def _show_avatar_details(self, item: CachedAvatar) -> None:
        mtime = datetime.fromtimestamp(item.modified_ts).strftime("%Y-%m-%d %H:%M")
        self._out(f"\n  Archivo      : {item.path}")
        self._out(f"  Tamaño       : {item.size_mb:.2f} MB | Modificado: {mtime}")
        self._out(f"  Geometría    : {item.vertices} vértices, {item.triangles} triángulos")
        self._out(f"  Tipo / Vistas: {_kind_label(item)} | {item.view_count} vista(s)")
        f_l, f_r = item.finger_counts
        if f_l or f_r:
            self._out(f"  Dedos rig    : izq={f_l}, der={f_r} (automático)")
        src_txt = str(item.source_image) if item.source_image else "(no registrada)"
        if item.source_image and not item.source_exists:
            src_txt += " [no encontrada en disco]"
        self._out(f"  Imagen origen: {src_txt}")
        self._out(f"  Puntos a mano: {'sí' if item.has_manual_points else 'no'}")
        if item.notes:
            self._out("  Avisos:")
            for note in item.notes:
                self._out(f"    - {note}")
        else:
            self._out("  Avisos       : ninguno")

    def _resolve_source_image(self, item: CachedAvatar) -> Path | None:
        if item.source_exists and item.source_image is not None:
            return item.source_image
        self._out("  Este modelo en caché no tiene su imagen original accesible.")
        path = clean_user_path(self._ask("  Ruta de la imagen original (Enter para cancelar): "))
        if path is None or not path.is_file():
            if path is not None:
                self._out(f"  No se encontró la imagen: {path}")
            return None
        return path

    def action_manage_cache(self) -> None:
        while True:
            self._out("\n--- Modelos en caché (cache/avatars/) ---")
            items = list_cached_avatars(self.cache_dir)
            self._print_catalog(items)
            if not items:
                return
            self._out("  [l] Limpiar todo el caché de avatares | Enter para volver")
            raw = self._ask("  Elige # para gestionar o [l]: ").lower()
            if not raw:
                return
            if raw == "l":
                if self._confirm(f"  ¿Eliminar los {len(items)} modelos .glb del caché?", default=False):
                    removed = clear_avatar_cache(self.cache_dir)
                    if self.settings.active_glb and not self.settings.active_glb.is_file():
                        self.settings.active_glb = None
                    self._out(f"  Se eliminaron {removed} modelos del caché.")
                return
            if not raw.isdigit() or not 1 <= int(raw) <= len(items):
                self._out("  Opción inválida.")
                continue

            item = items[int(raw) - 1]
            self._show_avatar_details(item)
            self._out("  [1] Usar  [2] Iniciar en vivo  [3] Editar puntos  [4] Quitar puntos  [5] Eliminar  [0] Volver")
            sub = self._ask("  Acción: ").lower()
            if sub == "1":
                self.settings.active_glb = item.path
                self._out(f"  Modelo activo: {item.name}")
            elif sub == "2":
                self.settings.active_glb = item.path
                self._launch_avatar(item.path)
            elif sub == "3":
                src = self._resolve_source_image(item)
                if src is not None and self._run_points_editor(src):
                    if self._confirm("  ¿Regenerar el modelo ahora?", default=True):
                        self._rebuild_image(src, previous_glb=item.path)
            elif sub == "4":
                src = self._resolve_source_image(item)
                if src is not None:
                    if delete_manual_points(src, self.cache_dir):
                        self._out("  Puntos manuales eliminados.")
                        if self._confirm("  ¿Regenerar con pose automática?", default=True):
                            self._rebuild_image(src, previous_glb=item.path)
                    else:
                        self._out("  Esa imagen no tenía puntos manuales guardados.")
            elif sub == "5":
                if self._confirm(f"  ¿Eliminar {item.path.name}?", default=False):
                    rm_pts = item.has_manual_points and self._confirm(
                        "  ¿Eliminar también sus puntos manuales?", default=False
                    )
                    delete_cached_avatar(item.path, delete_points=rm_pts, cache_dir=self.cache_dir)
                    if self.settings.active_glb == item.path:
                        self.settings.active_glb = None
                    self._out(f"  Eliminado: {item.path.name}")

    def action_edit_points(self) -> None:
        self._out("\n--- Editar puntos de referencia del esqueleto ---")
        items = list_cached_avatars(self.cache_dir)
        self._print_catalog(items)
        self._out("  [r] Escribir ruta de una imagen directamente | Enter para volver")
        choice = self._ask("  Elige # del caché o [r]: ").lower()
        if not choice:
            return
        prev_glb: Path | None = None
        if choice == "r":
            src = clean_user_path(self._ask("  Ruta de la imagen: "))
            if src is None or not src.is_file():
                if src is not None:
                    self._out(f"  No se encontró la imagen: {src}")
                return
        elif choice.isdigit() and 1 <= int(choice) <= len(items):
            picked = items[int(choice) - 1]
            prev_glb = picked.path
            src = self._resolve_source_image(picked)
            if src is None:
                return
        else:
            self._out("  Opción inválida.")
            return

        if self._run_points_editor(src):
            if self._confirm("  ¿Construir / actualizar el avatar 3D ahora?", default=True):
                self._rebuild_image(src, previous_glb=prev_glb)

    def _launch_avatar(self, glb: Path | None) -> None:
        from curituber.app.avatar_runner import run_avatar_loop

        s = self.settings
        target = glb if glb is not None else ensure_default_mannequin(self.cache_dir)
        self._out(f"\n  Iniciando avatar 3D con {target.name} (cierra con Q o ESC para volver al menú)...")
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
        self._out(
            f"  [Resumen] frames={stats.frames} | avg_fps={stats.avg_fps:.1f} | "
            f"avg_pipe={stats.avg_track_ms:.1f}ms | peak_rss={stats.peak_rss_mb:.1f}MB"
        )

    def action_run_live(self) -> None:
        if self.settings.active_glb is None:
            items = list_cached_avatars(self.cache_dir)
            if items:
                self._out("\n--- Elegir modelo para iniciar ---")
                self._print_catalog(items)
                self._out("  [Enter] Iniciar con el maniquí base")
                picked = self._pick_cached_index(items, "  Número del modelo o Enter para maniquí: ")
                if picked is not None:
                    self.settings.active_glb = picked.path
        self._launch_avatar(self.settings.active_glb)

    def action_configure(self) -> None:
        s = self.settings
        while True:
            self._out("\n--- Opciones de captura y vista en vivo ---")
            self._out(f"  [1] Fondo           : {s.bg_mode}")
            self._out(f"  [2] Encuadre        : {s.framing}")
            self._out(f"  [3] Cámara PIP      : {'sí' if s.show_cam else 'no'}")
            self._out(f"  [4] Modelo Pose     : {s.pose_model}")
            self._out(f"  [5] Tracking manos  : {s.hands_mode}")
            self._out(f"  [6] Tracking cara   : {'sí' if s.enable_face else 'no'}")
            self._out(f"  [7] Lip-sync mic    : {'sí' if s.enable_mic else 'no'}")
            self._out(f"  [8] Espejo cámara   : {'sí' if s.mirror else 'no'}")
            self._out(f"  [9] Cámara (device) : {s.device}")
            self._out(f"  [g] GPU al importar : {'sí (auto)' if s.prefer_gpu else 'solo CPU'}")
            choice = self._ask("  Cambia opción o Enter para volver: ").lower()
            if not choice:
                return
            if choice == "1":
                s.bg_mode = _cycle(_BG_CHOICES, s.bg_mode)
            elif choice == "2":
                s.framing = _cycle(_FRAMING_CHOICES, s.framing)
            elif choice == "3":
                s.show_cam = not s.show_cam
            elif choice == "4":
                s.pose_model = _cycle(_POSE_CHOICES, s.pose_model)
            elif choice == "5":
                s.hands_mode = _cycle(_HANDS_CHOICES, s.hands_mode)
            elif choice == "6":
                s.enable_face = not s.enable_face
            elif choice == "7":
                s.enable_mic = not s.enable_mic
            elif choice == "8":
                s.mirror = not s.mirror
            elif choice == "9":
                dev = self._ask("  Índice o ruta de cámara (ej. 0 o /dev/video0): ")
                if dev:
                    s.device = int(dev) if dev.isdigit() else dev
            elif choice == "g":
                s.prefer_gpu = not s.prefer_gpu

    def action_tools(self) -> None:
        self._out("\n--- Diagnóstico y modelos de IA ---")
        m_dir = get_models_dir(self.models_dir)
        for key, spec in MODEL_SPECS.items():
            path = m_dir / spec.filename
            status = f"{path.stat().st_size / (1024 * 1024):.1f} MB" if path.is_file() else "FALTA"
            self._out(f"  - {key:<12} [{spec.group:<8}] {status:<8} ({spec.filename})")
        self._out("  [1] Probar solo tracker de cámara (Hito 1)")
        self._out("  [2] Descargar modelos faltantes")
        choice = self._ask("  Elige [1], [2] o Enter para volver: ")
        if choice == "1":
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
            self._out(
                f"  [Tracker] frames={stats.frames} | avg_fps={stats.avg_fps:.1f} | "
                f"peak_rss={stats.peak_rss_mb:.1f}MB"
            )
        elif choice == "2":
            ensure_models(models_dir=m_dir)

    def run(self) -> int:
        actions: dict[str, Callable[[], None]] = {
            "1": self.action_import_image,
            "2": self.action_load_model,
            "3": self.action_manage_cache,
            "4": self.action_edit_points,
            "5": self.action_run_live,
            "6": self.action_configure,
            "7": self.action_tools,
        }
        while True:
            self._print_header()
            choice = self._ask("  Opción [0-7]: ")
            if choice in ("0", "q", "salir"):
                self._out("  Hasta luego.")
                return 0
            action = actions.get(choice)
            if action is None:
                self._out("  Opción no reconocida.")
                continue
            try:
                action()
            except Exception as exc:
                self._out(f"  [Error] {exc}")


def run_menu(
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Lanza el menú interactivo ligero en terminal."""
    return TerminalMenu(
        cache_dir=cache_dir,
        models_dir=models_dir,
        input_fn=input_fn,
        output_fn=output_fn,
    ).run()
