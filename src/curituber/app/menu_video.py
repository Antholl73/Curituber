"""Pantallas TUI para reemplazo de personajes en video (Modo Curis)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from curituber.app.menu_base import MenuBase, clean_user_path, cycle, find_index
from curituber.app.pasted_path import video_path_problem
from curituber.app.tui import MenuItem, menu_section
from curituber.assets.mannequin import ensure_default_mannequin
from curituber.assets.models import SAM21_MODEL_KEYS, ensure_models, missing_model_keys
from curituber.avatar.catalog import list_cached_avatars

_MODE_CHOICES = ("body", "head")
_MODE_LABELS = {"body": "cuerpo", "head": "cabeza"}
_MASK_STRIDES = (0, 1, 2, 3, 4, 6)
_INPAINT_STRIDES = (0, 2, 3, 4, 6)
_TINT_CHOICES = (0.0, 0.15, 0.25, 0.40, 0.60)
_MARGIN_CHOICES = (1.00, 1.06, 1.12, 1.20)


@dataclass
class VideoMenuSettings:
    """Preferencias de sesión para el flujo de video."""

    video_path: Path | None = None
    output_path: Path | None = None
    mode: str = "body"
    inpaint_background: bool = True
    enable_occlusion: bool = True
    detect_scenes: bool = True
    mask_stride: int = 0
    inpaint_stride: int = 0
    tint_strength: float = 0.25
    scale_margin: float = 1.12
    use_audio_lipsync: bool = False
    force_retrack: bool = False


def _cycle_val(options: tuple[Any, ...], current: Any, step: int = 1) -> Any:
    try:
        idx = options.index(current)
    except ValueError:
        idx = 0
    return options[(idx + step) % len(options)]


def _stride_label(val: int) -> str:
    return "auto" if val <= 0 else f"cada {val}"


class VideoScreens(MenuBase):
    """Pantalla de video: elegir clip, seleccionar personajes, opciones y exportar MP4."""

    def _vs(self) -> VideoMenuSettings:
        vs = getattr(self, "_video_settings", None)
        if vs is None:
            vs = VideoMenuSettings()
            self._video_settings = vs
            self._video_meta: Any = None
            self._video_shots: list[Any] | None = None
            self._video_targets: list[Any] | None = None
        return vs

    def _selection_summary(self) -> str:
        targets = getattr(self, "_video_targets", None)
        if not targets:
            return "automática (1 personaje)"
        shots = {t.shot_index for t in targets}
        return f"{len(targets)} personaje(s) en {len(shots)} plano(s)"

    def _video_header(self) -> list[str]:
        vs = self._vs()
        meta = getattr(self, "_video_meta", None)
        shots = getattr(self, "_video_shots", None)
        if vs.video_path is None:
            clip_txt = "(sin elegir)"
        elif meta is not None:
            n_shots = len(shots) if shots else 1
            clip_txt = (
                f"{vs.video_path.name} ({meta.width}×{meta.height} · {meta.fps:.0f} fps · "
                f"{meta.duration_s:.1f}s · {n_shots} plano(s))"
            )
        else:
            clip_txt = vs.video_path.name

        lines = [
            f"{self._ui.bold('Clip')}      : {clip_txt}",
            f"{self._ui.bold('Avatar')}    : {self._active_label()}",
            f"{self._ui.bold('Selección')} : {self._selection_summary()}",
        ]
        if vs.output_path is not None:
            lines.append(f"{self._ui.bold('Salida')}    : {vs.output_path.name}")
        if self._status is not None:
            lvl, msg = self._status
            tag = self._ui.ok("✓") if lvl == "ok" else (self._ui.warn("!") if lvl == "warn" else self._ui.err("✗"))
            lines.extend(("---", f"{tag} {msg}"))
        return self._ui.render_box("Video", lines)

    def _load_clip(self, path: Path) -> bool:
        from curituber.video.pipeline import analyze_video_shots

        vs = self._vs()
        self._ui.emit_lines([f"  Analizando {path.name}..."])
        with self._ui.busy():
            meta, shots, job = analyze_video_shots(
                path,
                cache_dir=self.cache_dir,
                detect_scenes=vs.detect_scenes,
            )
        vs.video_path = path
        vs.output_path = path.with_name(f"{path.stem}_curi.mp4")
        self._video_meta = meta
        self._video_shots = shots
        valid_shots = {s.index for s in shots}
        cached_tgts = job.load_targets()
        if cached_tgts and all(t.shot_index in valid_shots for t in cached_tgts):
            self._video_targets = cached_tgts
        else:
            self._video_targets = None
        self._set_status("ok", f"{path.name}: {len(shots)} plano(s), {meta.duration_s:.1f}s.")
        return True

    def _pick_video_file(self) -> bool:
        problem: str | None = None
        last: Path | None = None
        while True:
            self._ui.clear()
            lines = ["Pega o escribe la ruta del video (.mp4, .mkv, .mov, .webm)."]
            if problem:
                lines.extend(("---", f"{self._ui.err('✗')} {problem}", f"Ruta: {last}"))
            self._ui.emit_lines(self._ui.render_box("Elegir clip", lines))
            raw = self._ui.ask_text("  Ruta del video (Enter para volver): ")
            path = clean_user_path(raw)
            if path is None:
                return False
            problem = video_path_problem(path)
            last = path
            if problem is None:
                return self._load_clip(path)

    def _ensure_video_models(self, keys: list[str]) -> None:
        missing = missing_model_keys(keys, models_dir=self.models_dir)
        if not missing:
            return
        self._ui.emit_lines([f"  Descargando {len(missing)} modelo(s) faltante(s)..."])
        with self._ui.busy():
            ensure_models(keys=missing, models_dir=self.models_dir)

    def _avatar_options(self) -> tuple[Path, list[Any]]:
        from curituber.app.video_picker_model import AvatarOption

        default_glb = (
            self.settings.active_glb.resolve()
            if (self.settings.active_glb is not None and self.settings.active_glb.is_file())
            else ensure_default_mannequin(self.cache_dir).resolve()
        )
        options = [AvatarOption(default_glb.stem, default_glb)]
        seen = {default_glb}
        for entry in list_cached_avatars(self.cache_dir):
            p = entry.path.resolve()
            if p not in seen:
                options.append(AvatarOption(entry.name, p))
                seen.add(p)
        return default_glb, options

    def _select_video_targets(self) -> bool:
        vs = self._vs()
        if vs.video_path is None and not self._pick_video_file():
            return False
        assert vs.video_path is not None
        if self._video_shots is None and not self._load_clip(vs.video_path):
            return False

        self._ensure_video_models(list(SAM21_MODEL_KEYS))
        _, avatars = self._avatar_options()

        from curituber.app.video_picker import pick_video_targets

        self._ui.emit_lines(["  Abriendo selector de personajes (Enter confirmar · Esc cancelar)..."])
        with self._ui.busy():
            picked = pick_video_targets(
                vs.video_path,
                self._video_shots or [],
                avatars,
                default_mode="head" if vs.mode == "head" else "body",
                initial_targets=self._video_targets,
                models_dir=self.models_dir,
                prefer_gpu=self.settings.prefer_gpu,
            )
        if not picked:
            self._set_status("warn", "Selección cancelada.")
            return False
        self._video_targets = picked
        self._set_status("ok", f"Selección guardada: {self._selection_summary()}.")
        return True

    def _choose_default_avatar(self) -> None:
        items = list_cached_avatars(self.cache_dir)
        options = [
            MenuItem(
                f"idx:{i}",
                f"{'★ ' if self.settings.active_glb == it.path else ''}{it.name}",
                key=str(i + 1),
                hint=f"{it.size_mb:.1f} MB",
            )
            for i, it in enumerate(items)
        ]
        options.append(
            MenuItem(
                "mannequin",
                f"{'★ ' if self.settings.active_glb is None else ''}Maniquí base",
                key="m",
            )
        )
        options.append(MenuItem("back", "Volver", key="0"))
        choice, _ = self._ui.select("Avatar por defecto", options, cancel_value="back")
        if choice in (None, "back"):
            return
        if choice == "mannequin":
            self.settings.active_glb = None
            new_glb = ensure_default_mannequin(self.cache_dir).resolve()
        elif choice.startswith("idx:"):
            new_glb = items[int(choice[4:])].path.resolve()
            self.settings.active_glb = new_glb
        else:
            return

        targets = self._video_targets
        if targets:
            unique_glbs = {t.avatar_glb.resolve() for t in targets}
            if len(unique_glbs) <= 1 or self._ui.confirm(
                "¿Aplicar este avatar a todos los personajes seleccionados?", default=True
            ):
                self._video_targets = [replace(t, avatar_glb=new_glb) for t in targets]
        self._set_status("ok", f"Avatar: {self._active_label()}.")

    def _edit_output_path(self) -> None:
        vs = self._vs()
        cur = str(vs.output_path) if vs.output_path is not None else ""
        raw = self._ui.ask_text(f"  Ruta de salida .mp4 [{cur or 'auto'}]: ")
        path = clean_user_path(raw)
        if path is None:
            return
        if path.suffix.lower() != ".mp4":
            path = path.with_suffix(".mp4")
        vs.output_path = path
        self._set_status("ok", f"Salida: {path.name}")

    def _video_more_options(self) -> None:
        vs = self._vs()
        cur_val: str | None = "avatar"
        while True:
            out_name = vs.output_path.name if vs.output_path is not None else "(auto)"
            options = [
                MenuItem("avatar", f"Avatar          : {self._active_label()}", key="1"),
                MenuItem("output", f"Salida          : {out_name}", key="2"),
                menu_section("---"),
                MenuItem("scenes", f"Cortes de plano : {'sí' if vs.detect_scenes else 'no'}", key="3", hint="←/→"),
                MenuItem("mstride", f"Paso máscaras   : {_stride_label(vs.mask_stride)}", key="4", hint="←/→"),
                MenuItem("istride", f"Paso borrado    : {_stride_label(vs.inpaint_stride)}", key="5", hint="←/→"),
                MenuItem("tint", f"Tinte escena    : {int(round(vs.tint_strength * 100))} %", key="6", hint="←/→"),
                MenuItem("margin", f"Margen tamaño   : {vs.scale_margin:.2f}×", key="7", hint="←/→"),
                MenuItem("lipsync", f"Lip-sync audio  : {'sí' if vs.use_audio_lipsync else 'no'}", key="8", hint="←/→"),
                MenuItem("gpu", f"GPU             : {'sí' if self.settings.prefer_gpu else 'solo CPU'}", key="9", hint="←/→"),
                MenuItem("force", f"Ignorar caché   : {'sí' if vs.force_retrack else 'no'}", key="f", hint="←/→"),
                menu_section("---"),
                MenuItem("back", "Volver", key="0"),
            ]
            choice, act = self._ui.select(
                "Más opciones",
                options,
                header_boxes=[self._video_header()],
                initial=find_index(options, cur_val),
                cancel_value="back",
                allow_left_right=True,
                footer="↑/↓ mover · Enter o ←/→ cambiar · Esc volver",
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            step = -1 if act == "LEFT" else 1
            if choice == "avatar":
                self._choose_default_avatar()
            elif choice == "output":
                self._edit_output_path()
            elif choice == "scenes":
                vs.detect_scenes = not vs.detect_scenes
                self._video_shots = None
                self._video_targets = None
            elif choice == "mstride":
                vs.mask_stride = _cycle_val(_MASK_STRIDES, vs.mask_stride, step)
            elif choice == "istride":
                vs.inpaint_stride = _cycle_val(_INPAINT_STRIDES, vs.inpaint_stride, step)
            elif choice == "tint":
                vs.tint_strength = _cycle_val(_TINT_CHOICES, vs.tint_strength, step)
            elif choice == "margin":
                vs.scale_margin = _cycle_val(_MARGIN_CHOICES, vs.scale_margin, step)
            elif choice == "lipsync":
                vs.use_audio_lipsync = not vs.use_audio_lipsync
            elif choice == "gpu":
                self.settings.prefer_gpu = not self.settings.prefer_gpu
            elif choice == "force":
                vs.force_retrack = not vs.force_retrack

    def _generate_video(self) -> None:
        vs = self._vs()
        if vs.video_path is None and not self._pick_video_file():
            return
        assert vs.video_path is not None

        if not self._video_targets:
            mode_pick, _ = self._ui.select(
                "Sin personajes seleccionados",
                [
                    MenuItem("pick", "Abrir selector de personajes", key="1", hint="recomendado"),
                    MenuItem("auto", "Seguir en modo automático", key="2", hint="1 personaje, sin borrar fondo"),
                    MenuItem("back", "Cancelar", key="0"),
                ],
                cancel_value="back",
            )
            if mode_pick in (None, "back"):
                return
            if mode_pick == "pick" and not self._select_video_targets():
                return

        targets = self._video_targets
        needed = ["pose_art", "depth_small", "hand"]
        if targets and any(t.prompts for t in targets):
            needed.extend(SAM21_MODEL_KEYS)
            if vs.inpaint_background and any(t.mode == "body" and t.prompts for t in targets):
                needed.append("lama")
        self._ensure_video_models(needed)

        from curituber.video.contracts import VideoSwapConfig
        from curituber.video.pipeline import swap_video

        cfg = VideoSwapConfig(
            mode="head" if vs.mode == "head" else "body",
            prefer_gpu=self.settings.prefer_gpu,
            use_audio_lipsync=vs.use_audio_lipsync,
            detect_scenes=vs.detect_scenes,
            force_retrack=vs.force_retrack,
            mask_stride=vs.mask_stride,
            inpaint_background=vs.inpaint_background,
            inpaint_stride=vs.inpaint_stride,
            enable_occlusion=vs.enable_occlusion,
            tint_strength=vs.tint_strength,
            scale_margin=vs.scale_margin,
        )
        default_glb = self.settings.active_glb
        self._ui.emit_lines([f"  Procesando {vs.video_path.name}..."])
        with self._ui.busy():
            res = swap_video(
                vs.video_path,
                vs.output_path,
                glb_path=None if targets else default_glb,
                targets=targets,
                config=cfg,
                cache_dir=self.cache_dir,
                models_dir=self.models_dir,
                on_status=lambda msg: self._ui.emit_lines([f"  · {msg}"]),
            )
        vs.force_retrack = False
        self._set_status(
            "ok",
            f"Listo: {res.output_path.name} ({res.frames_rendered} frames · {res.elapsed_s:.1f}s)",
        )

    def _clear_video_cache(self) -> None:
        from curituber.video.job import clear_video_cache, video_cache_summary

        count, mb = video_cache_summary(self.cache_dir)
        if count == 0:
            self._set_status("warn", "El caché de videos ya está vacío.")
            return
        if self._ui.confirm(f"¿Eliminar {count} elemento(s) del caché de videos ({mb:.1f} MB)?", default=False):
            with self._ui.busy():
                removed = clear_video_cache(self.cache_dir)
            self._video_targets = None
            self._set_status("ok", f"Se eliminaron {removed} elemento(s) del caché de videos.")

    def action_video(self) -> None:
        """Pantalla principal de reemplazo de personajes en video."""
        from curituber.video.job import video_cache_summary

        vs = self._vs()
        cur_val: str | None = "pick_clip" if vs.video_path is None else "run"
        while True:
            n_jobs, jobs_mb = video_cache_summary(self.cache_dir)
            cache_hint = f"{n_jobs} elemento(s) · {jobs_mb:.1f} MB" if n_jobs else "vacío"
            targets = getattr(self, "_video_targets", None)
            if targets:
                modes = {t.mode for t in targets}
                mode_lbl = _MODE_LABELS[next(iter(modes))] if len(modes) == 1 else "mixto"
            else:
                mode_lbl = _MODE_LABELS.get(vs.mode, vs.mode)

            options = [
                MenuItem("pick_clip", "Elegir clip", key="1", hint="pegar o escribir ruta"),
                MenuItem("select", "Seleccionar personajes", key="2", hint="clics, modo y avatar"),
                MenuItem("run", "Generar video", key="3", hint="exportar MP4"),
                menu_section("---"),
                MenuItem("mode", f"Modo        : {mode_lbl}", key="4", hint="←/→"),
                MenuItem(
                    "inpaint",
                    f"Fondo       : {'borrar (LaMa)' if vs.inpaint_background else 'mantener'}",
                    key="5",
                    hint="←/→",
                ),
                MenuItem(
                    "occlusion",
                    f"Oclusiones  : {'sí' if vs.enable_occlusion else 'no'}",
                    key="6",
                    hint="←/→",
                ),
                MenuItem("more", "Más opciones", key="7", hint="salida, avatar, paso, tinte, escala"),
                menu_section("---"),
                MenuItem("clear_cache", "Limpiar caché de videos", key="8", hint=cache_hint),
                MenuItem("back", "Volver", key="0"),
            ]
            choice, act = self._ui.select(
                "",
                options,
                header_boxes=[self._video_header()],
                initial=find_index(options, cur_val),
                cancel_value="back",
                allow_left_right=True,
                footer="↑/↓ mover · Enter elegir · ←/→ cambiar · Esc volver",
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            step = -1 if act == "LEFT" else 1
            if choice == "pick_clip":
                if self._pick_video_file():
                    cur_val = "select" if not self._video_targets else "run"
            elif choice == "select":
                if self._select_video_targets():
                    cur_val = "run"
            elif choice == "run":
                self._generate_video()
            elif choice == "mode":
                vs.mode = cycle(_MODE_CHOICES, vs.mode, step)
                if self._video_targets:
                    new_m = "head" if vs.mode == "head" else "body"
                    self._video_targets = [replace(t, mode=new_m) for t in self._video_targets]
            elif choice == "inpaint":
                vs.inpaint_background = not vs.inpaint_background
            elif choice == "occlusion":
                vs.enable_occlusion = not vs.enable_occlusion
            elif choice == "more":
                self._video_more_options()
            elif choice == "clear_cache":
                self._clear_video_cache()
