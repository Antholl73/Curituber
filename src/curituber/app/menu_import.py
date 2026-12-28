"""Pantalla «Importar personaje»: imagen u hoja de 4 vistas, puntos, crear el avatar y prompts IA.

Sigue el mismo esquema que «Reemplazar en video»: cabecera con lo elegido y el último resultado,
pasos numerados, opciones con ←/→ y la creación con barra por fases y Esc para cancelar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from curituber.app.ai_prompts import AI_SHEET_PROMPTS, PromptTemplate
from curituber.app.image_picker import image_facts, pick_image, short_folder
from curituber.app.menu_base import (
    back_items,
    clean_user_path,
    face_label,
    info_line,
    setting_item,
)
from curituber.app.menu_gpu import GpuScreens
from curituber.app.tui import MenuItem, copy_to_clipboard, menu_section, wrap_lines
from curituber.avatar.catalog import delete_cached_avatar, import_external_glb
from curituber.avatar.pipeline import (
    AvatarBuildResult,
    build_or_load_avatar,
    compute_avatar_cache_path,
    propose_points,
    store_points,
)
from curituber.avatar.pose_points import points_path

_ACTION_ROWS = frozenset({"image", "points", "build", "live", "glb", "prompts"})


@dataclass
class ImportMenuSettings:
    """Lo elegido en «Importar personaje» durante la sesión."""

    image: Path | None = None
    force_matting: bool = False  # Recorte de fondo: forzar IS-Net aunque la imagen tenga alfa
    rebuild: bool = False  # Si la imagen ya está importada: reconstruir en vez de reutilizar
    last_result: AvatarBuildResult | None = None


def _detail_text(res: AvatarBuildResult) -> str:
    kind = "cuerpo completo" if res.is_full_body else "solo torso"
    f_l, f_r = res.finger_counts
    parts = [kind, f"{res.view_count} vista(s)"]
    if f_l or f_r:
        parts.append(f"dedos {f_l}+{f_r}")
    parts.append(face_label(res.has_mouth))
    return " · ".join(parts)


class ImportScreens(GpuScreens):
    """Crear avatares desde una imagen (también los reconstruye «Mis avatares»)."""

    def _imp(self) -> ImportMenuSettings:
        st = getattr(self, "_import_settings", None)
        if st is None:
            st = ImportMenuSettings()
            self._import_settings = st
        return st

    # --- Piezas compartidas con «Mis avatares» ----------------------------------------------

    def _run_points_editor(self, image: Path) -> bool:
        """Abre el editor sobre `image` y guarda; False si se cancela."""
        from curituber.app.points_editor import edit_points
        from curituber.avatar.image_source import load_reference_rgba

        self._ui.clear()
        self._ui.emit_lines(
            self._screen_box(
                "Editar puntos",
                [
                    info_line(self._ui, "Imagen", image.name),
                    "Detectando la postura inicial y abriendo la ventana del editor...",
                    self._ui.dim("En la ventana: [M] cambia entre Cuerpo, Manos y Cara (ojos y boca)."),
                ],
            )
        )
        with self._ui.busy():
            edited = edit_points(
                load_reference_rgba(image),
                propose_points(image, cache_dir=self.cache_dir, models_dir=self.models_dir),
            )
        if edited is None:
            self._set_status("warn", "Edición de puntos cancelada: no se guardó nada.")
            return False
        store_points(image, edited, cache_dir=self.cache_dir)
        self._set_status("ok", f"Puntos guardados para {image.name}.")
        return True

    def _build_avatar(
        self,
        image: Path,
        *,
        force: bool = False,
        force_matting: bool = False,
        previous_glb: Path | None = None,
    ) -> AvatarBuildResult | None:
        """Crea (o recupera del caché) el avatar de `image`, lo activa y ofrece borrar el viejo."""
        cached = compute_avatar_cache_path(image, self.cache_dir, force_matting=force_matting)
        kwargs = {
            "cache_dir": self.cache_dir,
            "models_dir": self.models_dir,
            "force": force,
            "force_matting": force_matting,
            "prefer_gpu": self.settings.prefer_gpu,
        }
        if cached.is_file() and not force:
            res: AvatarBuildResult | None = build_or_load_avatar(image, **kwargs)
        else:
            info = [
                info_line(self._ui, "Imagen", image_facts(image)),
                info_line(self._ui, "Recorte", "forzar IS-Net" if force_matting else "automático"),
                info_line(self._ui, "Gráfica", self._gpu_menu_label()),
            ]
            res = self._run_task(
                "Crear avatar 3D",
                info,
                lambda progress, cancel: build_or_load_avatar(
                    image, **kwargs, on_progress=progress, cancel_event=cancel
                ),
                cancelled_text="Creación cancelada: no se guardó nada.",
            )
        if res is None:
            return None

        self.settings.active_glb = res.glb_path
        self._imp().last_result = res
        origin = "del caché" if res.cached else f"creado en {res.elapsed_s:.1f} s"
        notes = f" · {len(res.notes)} aviso(s)" if res.notes else ""
        self._set_status("ok", f"Listo: {res.glb_path.name} ({origin}){notes}")
        if (
            previous_glb is not None
            and previous_glb != res.glb_path
            and previous_glb.is_file()
            and self._ui.confirm(
                f"¿Eliminar la versión anterior del caché ({previous_glb.name})?", default=True
            )
        ):
            delete_cached_avatar(previous_glb, cache_dir=self.cache_dir)
            self._set_status("ok", f"Actualizado a {res.glb_path.name} (anterior eliminada){notes}")
        return res

    # --- Pantalla «Importar personaje» ------------------------------------------------------

    def _import_context(self) -> list[str]:
        st = self._imp()
        ui = self._ui
        if st.image is None:
            lines = [info_line(ui, "Imagen", "(sin elegir)")]
        else:
            try:
                facts = image_facts(st.image)
            except (OSError, ValueError):
                facts = f"{st.image.name} (no se puede leer)"
            has_points = points_path(st.image, self.cache_dir).is_file()
            cached = compute_avatar_cache_path(
                st.image, self.cache_dir, force_matting=st.force_matting
            ).is_file()
            if not cached:
                cache_txt = "nueva"
            elif st.rebuild:
                cache_txt = "ya importada · se reconstruirá"
            else:
                cache_txt = "ya importada · se reutilizará"
            lines = [
                info_line(ui, "Imagen", facts),
                info_line(ui, "Carpeta", short_folder(st.image.parent)),
                info_line(ui, "Puntos", "a mano (guardados)" if has_points else "automáticos"),
                info_line(ui, "Caché", cache_txt),
            ]
        res = st.last_result
        if res is not None:
            lines.extend(
                (
                    "---",
                    info_line(ui, "Resultado", res.glb_path.name),
                    info_line(ui, "Detalle", _detail_text(res)),
                )
            )
            lines.extend(info_line(ui, "Aviso", note) for note in res.notes)
        return lines

    def _choose_import_image(self) -> bool:
        path = pick_image(
            self._ui,
            title="Elegir imagen",
            intro=[
                "Copia la imagen y pégala aquí, o escribe su ruta (PNG, JPG o WEBP).",
                "Sirve una imagen del personaje o una hoja con sus 4 vistas.",
            ],
            prompt="  Ruta de la imagen: ",
        )
        if path is None:
            return False
        st = self._imp()
        if path != st.image:
            st.image = path
            st.rebuild = False
            st.last_result = None
        self._set_status("ok", f"Imagen elegida: {path.name}.")
        return True

    def _create_from_image(self) -> None:
        st = self._imp()
        if st.image is None and not self._choose_import_image():
            return
        assert st.image is not None
        self._build_avatar(st.image, force=st.rebuild, force_matting=st.force_matting)

    def action_import(self) -> None:
        """Importar personaje: pasos, opciones y otras formas de traer un avatar."""
        st = self._imp()
        cur: str | None = "image" if st.image is None else "build"
        while True:
            items = [
                menu_section("PASOS"),
                MenuItem("image", "Elegir imagen", key="1", hint="imagen u hoja de 4 vistas"),
                MenuItem("points", "Editar puntos", key="2", hint="opcional · cuerpo, manos, ojos y boca"),
                MenuItem("build", "Crear avatar 3D", key="3", hint="genera el .glb y lo activa"),
            ]
            if st.last_result is not None and st.last_result.glb_path.is_file():
                items.append(
                    MenuItem("live", "Abrir en vivo", key="a", hint=st.last_result.glb_path.name)
                )
            items += [
                menu_section("OPCIONES"),
                setting_item(
                    "matting",
                    "Recorte de fondo",
                    "forzar IS-Net" if st.force_matting else "automático",
                    key="4",
                ),
                setting_item(
                    "rebuild", "Si ya existe", "reconstruir" if st.rebuild else "reutilizar", key="5"
                ),
                setting_item("gpu", "Gráfica", self._gpu_menu_label(), key="g", hint="Enter detalles"),
                menu_section("OTRAS FORMAS"),
                MenuItem("glb", "Desde archivo .glb", key="6", hint="modelo 3D ya riggeado"),
                MenuItem("prompts", "Prompts para hoja de 4 vistas", key="p", hint="pedirla a una IA"),
                *back_items(),
            ]
            choice, act = self._screen(
                "Importar personaje", self._import_context(), items, current=cur, settings=True
            )
            if choice in (None, "back"):
                return
            cur = choice
            if choice in _ACTION_ROWS and act != "ENTER":
                continue  # ←/→ solo cambian valores: no abren ventanas ni empiezan nada
            if choice == "image":
                if self._choose_import_image():
                    cur = "build"
            elif choice == "points":
                if st.image is None and not self._choose_import_image():
                    continue
                assert st.image is not None
                if self._run_points_editor(st.image):
                    st.last_result = None
                    cur = "build"
            elif choice == "build":
                self._create_from_image()
                if st.last_result is not None:
                    cur = "live"
            elif choice == "live" and st.last_result is not None:
                self._launch_avatar(st.last_result.glb_path)
            elif choice == "matting":
                st.force_matting = not st.force_matting
            elif choice == "rebuild":
                st.rebuild = not st.rebuild
            elif choice == "gpu":
                if act in ("LEFT", "RIGHT"):
                    self.settings.prefer_gpu = not self.settings.prefer_gpu
                else:
                    self.action_gpu()
            elif choice == "glb":
                self._import_external_glb_flow()
            elif choice == "prompts":
                self.action_ai_prompts()

    def _import_external_glb_flow(self) -> None:
        """Activa un .glb externo y, si se quiere, lo guarda en «Mis avatares»."""
        ext = clean_user_path(self._ui.ask_text("  Ruta al archivo .glb (Enter para volver): "))
        if ext is None:
            return
        if not ext.is_file():
            self._set_status("err", f"No se encontró: {ext}")
            return
        if self._ui.confirm("¿Guardar una copia en «Mis avatares»?", default=True):
            custom_name = self._ui.ask_text(f"  Nombre (Enter = «{ext.stem}»): ")
            with self._ui.busy():
                dest = import_external_glb(ext, name=custom_name or None, cache_dir=self.cache_dir)
            self.settings.active_glb = dest
            self._set_status("ok", f"Guardado y activado: {dest.name}")
        else:
            self.settings.active_glb = ext
            self._set_status("ok", f"Activado (sin copiar): {ext.name}")

    # --- Prompts para pedir a una IA la hoja de 4 vistas ------------------------------------

    def action_ai_prompts(self) -> None:
        """Plantillas de prompt para pedir a una IA la hoja de 4 vistas del personaje."""
        by_key: dict[str, PromptTemplate] = {p.key: p for p in AI_SHEET_PROMPTS}
        cur: str | None = AI_SHEET_PROMPTS[0].key
        last_prompt = AI_SHEET_PROMPTS[0]
        context = [
            "1. Elige una plantilla y pulsa Enter para copiarla.",
            "2. En la IA, adjunta la imagen de tu personaje y pega el prompt.",
            "3. Importa la hoja que te devuelva con «Elegir imagen».",
        ]
        while True:
            items = [
                MenuItem(p.key, p.title, key=str(i), hint="Enter copiar")
                for i, p in enumerate(AI_SHEET_PROMPTS, 1)
            ] + [
                menu_section("---"),
                MenuItem("plain", "Ver texto plano sin recuadro", key="t"),
                MenuItem("back", "Volver", key="0"),
            ]

            # `fallback` fija la plantilla de esta vuelta (las opciones sin plantilla la muestran).
            def _preview(
                selected: MenuItem, width: int, fallback: PromptTemplate = last_prompt
            ) -> list[str]:
                tpl = by_key.get(selected.value, fallback)
                inner = max(24, width - 4)
                body = [self._ui.dim(tpl.summary), "---", *wrap_lines(tpl.text, inner)]
                return self._ui.render_box(f"Vista previa · {tpl.title}", body, width=width)

            choice, _ = self._screen(
                "Prompts para hoja de 4 vistas",
                context,
                items,
                current=cur,
                preview_fn=_preview,
                footer="↑/↓ ver plantilla · Enter copiar · [t] texto plano · Esc volver",
            )
            if choice in (None, "back"):
                return
            cur = choice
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
                self._ui.pause("Pulsa una tecla para volver...")
