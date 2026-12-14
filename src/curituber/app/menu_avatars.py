"""Pantallas de avatares: iniciar en vivo, "Mis avatares" (puntos, rehacer, borrar) e importar."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from curituber.app.menu_base import MenuBase, clean_user_path, face_label, kind_label
from curituber.app.tui import MenuItem, menu_section
from curituber.avatar.catalog import (
    CachedAvatar,
    clear_avatar_cache,
    delete_cached_avatar,
    delete_manual_points,
    import_external_glb,
    list_cached_avatars,
)
from curituber.avatar.pipeline import (
    build_or_load_avatar,
    compute_avatar_cache_path,
    propose_points,
    store_points,
)


class AvatarScreens(MenuBase):
    """Opciones 1-3 del menú principal: todo lo que crea, elige o borra avatares."""

    def _catalog_items(self, items: list[CachedAvatar]) -> list[MenuItem]:
        """Opciones del catálogo (★ = activo) con tamaño, tipo y vistas."""
        counts: dict[str, int] = {}
        for item in items:
            counts[item.name] = counts.get(item.name, 0) + 1
        out: list[MenuItem] = []
        for idx, item in enumerate(items, 1):
            mark = "★ " if self.settings.active_glb == item.path else ""
            label = f"{item.name} [{item.path.stem[-4:]}]" if counts[item.name] > 1 else item.name
            tags = [f"{item.size_mb:.1f} MB", kind_label(item)]
            if item.view_count > 1:
                tags.append(f"{item.view_count}v")
            if item.has_manual_points:
                tags.append("puntos")
            if item.notes:
                tags.append(f"{len(item.notes)} aviso(s)")
            out.append(
                MenuItem(
                    value=f"idx:{idx - 1}",
                    label=f"{mark}{label}",
                    key=str(idx),
                    hint=" · ".join(tags),
                )
            )
        return out

    def _run_points_editor(self, image: Path) -> bool:
        """Abre el editor sobre `image` y guarda; False si se cancela."""
        from curituber.app.points_editor import edit_points
        from curituber.avatar.image_source import load_reference_rgba

        self._ui.clear()
        self._ui.emit_lines(
            self._ui.render_box(
                "Editor de puntos de referencia",
                [
                    f"Imagen: {image.name}",
                    "Detectando postura inicial y abriendo la ventana del editor...",
                    "En la ventana pulsa [M] para alternar Cuerpo / Manos / Cara (ojos y boca).",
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
        """Construye el avatar de `image`, lo activa y ofrece borrar el viejo."""
        self._ui.emit_lines([f"  Construyendo avatar 3D desde {image.name}..."])
        res = build_or_load_avatar(
            image,
            cache_dir=self.cache_dir,
            models_dir=self.models_dir,
            force=force,
            force_matting=force_matting,
            prefer_gpu=self.settings.prefer_gpu,
        )
        tag = (
            "CACHÉ"
            if res.cached
            else f"GENERADO ({res.vertex_count} verts, {res.triangle_count} tris)"
        )
        kind = "cuerpo completo" if res.is_full_body else "solo torso"
        f_l, f_r = res.finger_counts
        fingers_txt = f" · dedos={f_l}+{f_r}" if (f_l or f_r) else ""
        summary = [
            f"Archivo : {res.glb_path.name} [{tag}]",
            f"Detalle : {kind} · {res.view_count} vista(s){fingers_txt} · {res.elapsed_s:.2f}s",
            f"Rostro  : {face_label(res.has_mouth)}",
        ]
        for note in res.notes:
            summary.append(f"Aviso   : {note}")
        self._ui.emit_lines(self._ui.render_box("Resultado de importación", summary))
        self.settings.active_glb = res.glb_path
        self._set_status(
            "ok", f"Listo: {res.glb_path.name} ({res.view_count} vista(s){fingers_txt})"
        )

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
        """Recuadro con toda la información de un avatar guardado."""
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
            (
                f"Tipo / Vistas : {kind_label(item)} · {item.view_count} vista(s) · dedos: "
                f"{fingers_line}"
            ),
            f"Rostro        : {face_label(item.has_mouth)}",
            f"Imagen origen : {src_txt}",
            f"Puntos a mano : {'sí' if item.has_manual_points else 'no'}",
        ]
        if item.notes:
            lines.append("---")
            for note in item.notes:
                lines.append(f"Aviso: {note}")
        return self._ui.render_box(f"Avatar · {item.name}", lines)

    def _resolve_source_image(self, item: CachedAvatar) -> Path | None:
        """Imagen original del avatar o, si falta, la pide."""
        if item.source_exists and item.source_image is not None:
            return item.source_image
        self._ui.emit_lines(["  Este modelo en caché no tiene su imagen original accesible."])
        path = clean_user_path(
            self._ui.ask_text("  Ruta de la imagen original (Enter para cancelar): ")
        )
        if path is None or not path.is_file():
            if path is not None:
                self._set_status("err", f"No se encontró la imagen: {path}")
            return None
        return path

    # --- 1. En vivo -------------------------------------------------------------------------

    def action_run_live(self) -> None:
        """1. En vivo con el avatar activo (o elegir uno guardado)."""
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
        """2. Mis avatares: lista el caché y abre las acciones del elegido."""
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
                if self._ui.confirm(
                    f"¿Eliminar los {len(items)} modelos .glb del caché?", default=False
                ):
                    removed = clear_avatar_cache(self.cache_dir)
                    if self.settings.active_glb and not self.settings.active_glb.is_file():
                        self.settings.active_glb = None
                    self._set_status("ok", f"Se eliminaron {removed} modelos del caché.")
                continue
            if not choice.startswith("idx:"):
                continue
            self._avatar_actions(items[int(choice[4:])])

    def _avatar_actions(self, item: CachedAvatar) -> None:
        """Submenú de un avatar: en vivo, activar, puntos, rehacer o borrar."""
        sub_items = [
            MenuItem("live", "Iniciar en vivo ahora", key="1"),
            MenuItem("use", "Dejar como avatar activo", key="2"),
            menu_section("---"),
            MenuItem("edit", "Editar puntos (cuerpo / manos / ojos / boca)", key="3"),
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
            self._edit_avatar_points(item)
        elif act == "rm_pts":
            self._remove_avatar_points(item)
        elif act == "rebuild":
            src = self._resolve_source_image(item)
            if src is not None:
                self._rebuild_image(src, force=True, previous_glb=item.path)
        elif act == "delete":
            self._delete_avatar(item)

    def _edit_avatar_points(self, item: CachedAvatar) -> None:
        """Abre el editor sobre la imagen original y ofrece reconstruir con los puntos nuevos."""
        src = self._resolve_source_image(item)
        if src is None or not self._run_points_editor(src):
            return
        if self._ui.confirm("¿Reconstruir el avatar con los nuevos puntos ahora?", default=True):
            self._rebuild_image(src, previous_glb=item.path)

    def _remove_avatar_points(self, item: CachedAvatar) -> None:
        """Borra los puntos manuales y ofrece reconstruir con la detección automática."""
        src = self._resolve_source_image(item)
        if src is None:
            return
        if not delete_manual_points(src, self.cache_dir):
            self._set_status("warn", "Este modelo no tenía puntos manuales guardados.")
            return
        self._set_status("ok", "Puntos manuales eliminados.")
        if self._ui.confirm("¿Reconstruir usando detección automática?", default=True):
            self._rebuild_image(src, previous_glb=item.path)

    def _delete_avatar(self, item: CachedAvatar) -> None:
        """Quita el .glb del caché (y, si se pide, sus puntos manuales)."""
        if not self._ui.confirm(f"¿Eliminar {item.path.name} del caché?", default=False):
            return
        rm_pts = item.has_manual_points and self._ui.confirm(
            "¿Eliminar también sus puntos manuales?", default=False
        )
        delete_cached_avatar(item.path, delete_points=rm_pts, cache_dir=self.cache_dir)
        if self.settings.active_glb == item.path:
            self.settings.active_glb = None
        self._set_status("ok", f"Eliminado: {item.path.name}")

    # --- 3. Importar nuevo personaje (imagen / hoja 4 vistas / .glb externo) ----------------

    def action_import(self) -> None:
        """3. Importar desde imagen / hoja de vistas o desde un .glb externo."""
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
        """Pide la imagen, deja editar puntos y construye el avatar."""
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

        wants_edit = self._ui.confirm(
            "¿Editar puntos de referencia antes de construir?", default=False
        )
        if wants_edit and not self._run_points_editor(path):
            return  # Edición cancelada: no se construye nada.

        force_matting = self._ui.confirm("¿Forzar recorte de fondo con IS-Net?", default=False)
        cached_path = compute_avatar_cache_path(path, self.cache_dir, force_matting=force_matting)
        force = False
        if cached_path.is_file():
            force = self._ui.confirm("Ya existe en caché. ¿Reconstruir de nuevo?", default=False)

        glb = self._rebuild_image(path, force=force, force_matting=force_matting)
        if glb is not None and self._ui.confirm(
            "¿Iniciar este avatar en vivo ahora?", default=False
        ):
            self._launch_avatar(glb)

    def _import_external_glb_flow(self) -> None:
        """Activa un .glb externo y, si se quiere, lo guarda."""
        ext = clean_user_path(self._ui.ask_text("  Ruta al archivo .glb (Enter para volver): "))
        if ext is None:
            return
        if not ext.is_file():
            self._set_status("err", f"No se encontró: {ext}")
            return
        if self._ui.confirm(
            "¿Guardar una copia en caché para tenerlo en Mis avatares?", default=True
        ):
            custom_name = self._ui.ask_text(f"  Nombre en caché (Enter = '{ext.stem}'): ")
            dest = import_external_glb(ext, name=custom_name or None, cache_dir=self.cache_dir)
            self.settings.active_glb = dest
            self._set_status("ok", f"Guardado y activado: {dest.name}")
        else:
            self.settings.active_glb = ext
            self._set_status("ok", f"Activado (externo): {ext.name}")
        if self._ui.confirm("¿Iniciar este modelo en vivo ahora?", default=False):
            self._launch_avatar(self.settings.active_glb)
