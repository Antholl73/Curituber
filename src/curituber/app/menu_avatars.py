"""Pantallas de avatares: iniciar en vivo y «Mis avatares» (puntos, reconstruir, borrar)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from curituber.app.image_picker import pick_image
from curituber.app.menu_base import back_items, face_label, info_line, kind_label, yes_no
from curituber.app.menu_import import ImportScreens
from curituber.app.tui import MenuItem, menu_section
from curituber.avatar.catalog import (
    CachedAvatar,
    cache_summary,
    clear_avatar_cache,
    delete_cached_avatar,
    delete_manual_points,
    inspect_cached_avatar,
    list_cached_avatars,
)


class AvatarScreens(ImportScreens):
    """Opciones 1 y 3 del menú principal: elegir, revisar, reconstruir o borrar avatares."""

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
                tags.append(f"{item.view_count} vistas")
            if item.has_manual_points:
                tags.append("puntos")
            if item.notes:
                tags.append(f"{len(item.notes)} aviso(s)")
            out.append(
                MenuItem(
                    value=f"idx:{idx - 1}",
                    label=f"{mark}{label}",
                    key=str(idx) if idx < 10 else None,
                    hint=" · ".join(tags),
                )
            )
        return out

    def _mannequin_item(self) -> MenuItem:
        star = "★ " if self.settings.active_glb is None else ""
        return MenuItem("mannequin", f"{star}Maniquí base", key="m", hint="integrado")

    def _details_lines(self, item: CachedAvatar) -> list[str]:
        """Toda la información de un avatar guardado, para la cabecera de sus acciones."""
        ui = self._ui
        mtime = datetime.fromtimestamp(item.modified_ts).strftime("%Y-%m-%d %H:%M")
        f_l, f_r = item.finger_counts
        fingers = f"dedos {f_l}+{f_r}" if (f_l or f_r) else "sin dedos sueltos"
        src_txt = str(item.source_image) if item.source_image else "(no registrada)"
        if item.source_image and not item.source_exists:
            src_txt += " [no encontrada]"
        lines = [
            info_line(ui, "Archivo", f"{item.path.name} · {item.size_mb:.2f} MB · {mtime}"),
            info_line(ui, "Geometría", f"{item.vertices} vértices · {item.triangles} triángulos"),
            info_line(
                ui,
                "Tipo",
                f"{kind_label(item)} · {item.view_count} vista(s) · {fingers} · "
                f"{face_label(item.has_mouth)}",
            ),
            info_line(ui, "Imagen", src_txt),
            info_line(ui, "Puntos", "a mano" if item.has_manual_points else "automáticos"),
        ]
        lines.extend(info_line(ui, "Aviso", note) for note in item.notes)
        return lines

    def _resolve_source_image(self, item: CachedAvatar) -> Path | None:
        """Imagen original del avatar o, si falta, la pide."""
        if item.source_exists and item.source_image is not None:
            return item.source_image
        return pick_image(
            self._ui,
            title=f"Imagen original de {item.name}",
            intro=[
                "No se encuentra la imagen original de este avatar.",
                "Cópiala y pégala aquí, o escribe su ruta.",
            ],
            prompt="  Ruta de la imagen original: ",
        )

    # --- 1. En vivo -------------------------------------------------------------------------

    def action_run_live(self) -> None:
        """1. En vivo con el avatar activo (si no hay, deja elegir uno guardado)."""
        if self.settings.active_glb is None:
            items = list_cached_avatars(self.cache_dir)
            if items:
                options = [
                    menu_section("GUARDADOS"),
                    *self._catalog_items(items),
                    *back_items(self._mannequin_item()),
                ]
                choice, _ = self._screen(
                    "Avatar en vivo",
                    ["¿Con qué avatar empiezas? Se queda como avatar activo."],
                    options,
                )
                if choice in (None, "back"):
                    return
                if choice.startswith("idx:"):
                    self.settings.active_glb = items[int(choice[4:])].path
        self._launch_avatar(self.settings.active_glb)

    # --- 3. Mis avatares --------------------------------------------------------------------

    def action_my_avatars(self) -> None:
        """3. Mis avatares: lista el caché y abre las acciones del elegido."""
        cur: str | None = None
        while True:
            items = list_cached_avatars(self.cache_dir)
            n_av, total_mb, _ = cache_summary(self.cache_dir)
            context = [
                info_line(self._ui, "Activo", self._active_label()),
                info_line(
                    self._ui,
                    "Guardados",
                    f"{n_av} avatar(es) · {total_mb:.1f} MB"
                    if n_av
                    else "ninguno todavía (crea uno en «Importar personaje»)",
                ),
            ]
            options: list[MenuItem] = []
            if items:
                options += [menu_section("GUARDADOS"), *self._catalog_items(items)]
            extra = [self._mannequin_item()]
            if items:
                extra.append(MenuItem("clear", "Limpiar todo el caché", key="l", hint=f"{n_av} avatar(es)"))
            options += back_items(*extra)

            choice, _ = self._screen("Mis avatares", context, options, current=cur)
            if choice in (None, "back"):
                return
            cur = choice
            if choice == "mannequin":
                self.settings.active_glb = None
                self._set_status("ok", "Avatar activo: Maniquí base.")
            elif choice == "clear":
                if self._ui.confirm(f"¿Eliminar los {len(items)} avatares guardados?", default=False):
                    with self._ui.busy():
                        removed = clear_avatar_cache(self.cache_dir)
                    if self.settings.active_glb and not self.settings.active_glb.is_file():
                        self.settings.active_glb = None
                    self._set_status("ok", f"Se eliminaron {removed} avatares.")
                    cur = None
            elif choice.startswith("idx:"):
                self._avatar_actions(items[int(choice[4:])])

    def _avatar_actions(self, item: CachedAvatar) -> None:
        """Acciones de un avatar; se queda en la pantalla hasta volver o borrarlo."""
        cur: str | None = "live"
        while True:
            options = [
                menu_section("USAR"),
                MenuItem("live", "Iniciar en vivo", key="1"),
                MenuItem(
                    "use",
                    "Dejar como avatar activo",
                    key="2",
                    hint="ya es el activo" if self.settings.active_glb == item.path else "",
                ),
                menu_section("EDITAR"),
                MenuItem("edit", "Editar puntos", key="3", hint="cuerpo, manos, ojos y boca"),
                MenuItem(
                    "rm_pts",
                    "Quitar puntos manuales",
                    key="4",
                    hint=f"tiene: {yes_no(item.has_manual_points)}",
                ),
                MenuItem("rebuild", "Reconstruir desde la imagen", key="5"),
                MenuItem("delete", "Eliminar", key="6", hint="borra el .glb del caché"),
                *back_items(),
            ]
            act, _ = self._screen(
                f"Avatar · {item.name}", self._details_lines(item), options, current=cur
            )
            if act in (None, "back"):
                return
            cur = act
            new_glb: Path | None = None
            if act == "live":
                self.settings.active_glb = item.path
                self._launch_avatar(item.path)
            elif act == "use":
                self.settings.active_glb = item.path
                self._set_status("ok", f"Avatar activo: {item.name}")
            elif act == "edit":
                new_glb = self._edit_avatar_points(item)
            elif act == "rm_pts":
                new_glb = self._remove_avatar_points(item)
            elif act == "rebuild":
                src = self._resolve_source_image(item)
                if src is not None:
                    res = self._build_avatar(src, force=True, previous_glb=item.path)
                    new_glb = res.glb_path if res is not None else None
            elif act == "delete" and self._delete_avatar(item):
                return
            if new_glb is not None and new_glb.is_file():
                item = inspect_cached_avatar(new_glb, self.cache_dir)  # Ver el avatar nuevo
            elif not item.path.is_file():
                return

    def _edit_avatar_points(self, item: CachedAvatar) -> Path | None:
        """Abre el editor sobre la imagen original y ofrece reconstruir con los puntos nuevos."""
        src = self._resolve_source_image(item)
        if src is None or not self._run_points_editor(src):
            return None
        if not self._ui.confirm("¿Reconstruir el avatar con los nuevos puntos ahora?", default=True):
            return None
        res = self._build_avatar(src, previous_glb=item.path)
        return res.glb_path if res is not None else None

    def _remove_avatar_points(self, item: CachedAvatar) -> Path | None:
        """Borra los puntos manuales y ofrece reconstruir con la detección automática."""
        src = self._resolve_source_image(item)
        if src is None:
            return None
        if not delete_manual_points(src, self.cache_dir):
            self._set_status("warn", "Este avatar no tenía puntos manuales guardados.")
            return None
        self._set_status("ok", "Puntos manuales eliminados.")
        if not self._ui.confirm("¿Reconstruir usando la detección automática?", default=True):
            return None
        res = self._build_avatar(src, previous_glb=item.path)
        return res.glb_path if res is not None else None

    def _delete_avatar(self, item: CachedAvatar) -> bool:
        """Quita el .glb del caché (y, si se pide, sus puntos manuales)."""
        if not self._ui.confirm(f"¿Eliminar {item.path.name}?", default=False):
            return False
        rm_pts = item.has_manual_points and self._ui.confirm(
            "¿Eliminar también sus puntos manuales?", default=False
        )
        delete_cached_avatar(item.path, delete_points=rm_pts, cache_dir=self.cache_dir)
        if self.settings.active_glb == item.path:
            self.settings.active_glb = None
        self._set_status("ok", f"Eliminado: {item.path.name}")
        return True
