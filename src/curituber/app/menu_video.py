"""Pantalla «Reemplazar en video» (modo Curis): clip, personajes, opciones y render MP4.

Sigue el mismo esquema que «Importar personaje»: cabecera con lo elegido, pasos numerados,
opciones con ←/→ y la generación con barra por fases y Esc para cancelar.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from curituber.app.menu_base import (
    back_items,
    clean_user_path,
    cycle,
    info_line,
    setting_item,
    yes_no,
)
from curituber.app.menu_gpu import GpuScreens
from curituber.app.menu_prefs import FLAG, Pref, apply_prefs, choice_pref
from curituber.app.pasted_path import video_path_problem
from curituber.app.tui import MenuItem, menu_section
from curituber.assets.mannequin import ensure_default_mannequin
from curituber.assets.models import SAM21_MODEL_KEYS, ensure_models, missing_model_keys
from curituber.avatar.catalog import list_cached_avatars

_MODE_CHOICES = ("body", "head")
_MODE_LABELS = {"body": "cuerpo", "head": "cabeza"}
_MASK_STRIDES = (0, 1, 2, 3, 4, 6)
_INPAINT_STRIDES = (0, 2, 3, 4, 6)
_OCCLUSION_STRIDES = (0, 1, 2, 4, 6)
_PREVIEW_SECONDS = 5.0
_TINT_CHOICES = (0.0, 0.15, 0.25, 0.40, 0.60)
_MARGIN_CHOICES = (1.00, 1.06, 1.12, 1.20)
_ACTION_ROWS = frozenset({"pick_clip", "select", "preview", "run", "open", "more", "clear_cache"})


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
    occlusion_stride: int = 0
    tint_strength: float = 0.25
    scale_margin: float = 1.12
    use_mouth_motion: bool = False
    force_retrack: bool = False
    output_custom: bool = False  # True si el usuario eligió la ruta de salida a mano
    last_output: Path | None = None  # Último MP4 generado (para «Abrir video»)


# Opciones de video que se recuerdan al volver a abrir Curituber (sección «video»). El clip, la
# salida y «volver a seguir» son de cada video y no se guardan.
VIDEO_PREFS: dict[str, Pref] = {
    "mode": choice_pref(_MODE_CHOICES),
    "inpaint_background": FLAG,
    "enable_occlusion": FLAG,
    "detect_scenes": FLAG,
    "mask_stride": choice_pref(_MASK_STRIDES),
    "inpaint_stride": choice_pref(_INPAINT_STRIDES),
    "occlusion_stride": choice_pref(_OCCLUSION_STRIDES),
    "tint_strength": choice_pref(_TINT_CHOICES),
    "scale_margin": choice_pref(_MARGIN_CHOICES),
    "use_mouth_motion": FLAG,
}


def _auto_output_path(video: Path) -> Path:
    """`<clip>_curi.mp4` o, si ya existe, `<clip>_curi_2.mp4`, `_3`... (nunca sobrescribe)."""
    base = video.with_name(f"{video.stem}_curi.mp4")
    if not base.exists():
        return base
    n = 2
    while True:
        cand = video.with_name(f"{video.stem}_curi_{n}.mp4")
        if not cand.exists():
            return cand
        n += 1


def open_with_default_app(path: Path) -> bool:
    """Abre un archivo o carpeta con la aplicación predeterminada del sistema."""
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
            return True
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen(
            [opener, str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except (OSError, AttributeError):
        return False


def _cycle_val(options: tuple[Any, ...], current: Any, step: int = 1) -> Any:
    try:
        idx = options.index(current)
    except ValueError:
        idx = 0
    return options[(idx + step) % len(options)]


def _stride_label(val: int) -> str:
    return "auto" if val <= 0 else f"cada {val}"


class VideoScreens(GpuScreens):
    """Pantalla de video: elegir clip, seleccionar personajes, opciones y exportar MP4."""

    def _pref_sections(self) -> dict[str, tuple[object, Mapping[str, Pref]]]:
        sections = super()._pref_sections()
        vs = getattr(self, "_video_settings", None)
        if vs is not None:
            sections["video"] = (vs, VIDEO_PREFS)
        return sections

    def _vs(self) -> VideoMenuSettings:
        vs = getattr(self, "_video_settings", None)
        if vs is None:
            vs = VideoMenuSettings()
            apply_prefs(vs, self._prefs_saved.get("video", {}), VIDEO_PREFS)
            self._video_settings = vs
            self._video_meta: Any = None
            self._video_shots: list[Any] | None = None
            self._video_targets: list[Any] | None = None
            self._video_job: Any = None
        return vs

    def _selection_summary(self) -> str:
        targets = getattr(self, "_video_targets", None)
        if not targets:
            return "automática (1 personaje)"
        shots = {t.shot_index for t in targets}
        return f"{len(targets)} personaje(s) en {len(shots)} plano(s)"

    def _video_context(self) -> list[str]:
        vs = self._vs()
        meta = getattr(self, "_video_meta", None)
        shots = getattr(self, "_video_shots", None)
        if vs.video_path is None:
            clip_txt = "(sin elegir)"
        elif meta is not None:
            n_shots = len(shots) if shots else 1
            clip_txt = (
                f"{vs.video_path.name} · {meta.width}×{meta.height} · {meta.fps:.0f} fps · "
                f"{meta.duration_s:.1f} s · {n_shots} plano(s)"
            )
        else:
            clip_txt = vs.video_path.name
        ui = self._ui
        lines = [
            info_line(ui, "Clip", clip_txt),
            info_line(ui, "Avatar", self._active_label()),
            info_line(ui, "Selección", self._selection_summary()),
        ]
        if vs.output_path is not None:
            lines.append(info_line(ui, "Salida", str(vs.output_path)))
        return lines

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
        vs.output_path = _auto_output_path(path)
        vs.output_custom = False
        self._video_meta = meta
        self._video_shots = shots
        self._video_job = job
        self._video_targets = self._restore_cached_targets(job, shots)
        self._set_status("ok", f"{path.name}: {len(shots)} plano(s), {meta.duration_s:.1f}s.")
        return True

    def _restore_cached_targets(self, job: Any, shots: list[Any]) -> list[Any] | None:
        """Recupera la selección guardada del clip si tiene clics (no la del modo automático).

        Los avatares que ya no existen se cambian por el avatar por defecto.
        """
        valid_shots = {s.index for s in shots}
        cached = job.load_targets()
        if not cached or not any(t.prompts for t in cached):
            return None
        if not all(t.shot_index in valid_shots for t in cached):
            return None
        fallback: Path | None = None
        restored = []
        for t in cached:
            if not t.avatar_glb.is_file():
                if fallback is None:
                    fallback, _ = self._avatar_options()
                t = replace(t, avatar_glb=fallback)
            restored.append(t)
        return restored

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

        from curituber.app.picker_process import pick_video_targets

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
        mannequin = MenuItem(
            "mannequin",
            f"{'★ ' if self.settings.active_glb is None else ''}Maniquí base",
            key="m",
            hint="integrado",
        )
        choice, _ = self._screen(
            "Avatar para el video",
            [
                info_line(self._ui, "Ahora", self._active_label()),
                self._ui.dim("Se usa en los personajes nuevos y en el modo automático."),
            ],
            [menu_section("GUARDADOS"), *options, *back_items(mannequin)] if options else back_items(mannequin),
        )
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
        vs.output_custom = True
        self._set_status("ok", f"Salida: {path}")

    def _video_more_options(self) -> None:
        vs = self._vs()
        cur: str | None = "avatar"
        while True:
            out_name = vs.output_path.name if vs.output_path is not None else "(auto)"
            options = [
                menu_section("SALIDA"),
                setting_item("avatar", "Avatar", self._active_label(), key="1", hint="Enter elegir"),
                setting_item("output", "Archivo", out_name, key="2", hint="Enter cambiar"),
                menu_section("CALIDAD Y VELOCIDAD"),
                setting_item("scenes", "Cortes de plano", yes_no(vs.detect_scenes), key="3"),
                setting_item("mstride", "Paso máscaras", _stride_label(vs.mask_stride), key="4"),
                setting_item("istride", "Paso borrado", _stride_label(vs.inpaint_stride), key="5"),
                setting_item("ostride", "Paso oclusiones", _stride_label(vs.occlusion_stride), key="6"),
                setting_item("gpu", "Gráfica", self._gpu_menu_label(), key="g", hint="Enter detalles"),
                setting_item("force", "Ignorar caché", yes_no(vs.force_retrack), key="f", hint="recalcular todo"),
                menu_section("ASPECTO"),
                setting_item("tint", "Tinte de escena", f"{int(round(vs.tint_strength * 100))} %", key="7"),
                setting_item("margin", "Margen tamaño", f"{vs.scale_margin:.2f}×", key="8"),
                setting_item("mouth", "Movimiento de boca", yes_no(vs.use_mouth_motion), key="9", hint="la del video"),
                *back_items(),
            ]
            choice, act = self._screen(
                "Reemplazar en video · más opciones",
                self._video_context(),
                options,
                current=cur,
                settings=True,
            )
            if choice in (None, "back"):
                return
            cur = choice
            step = -1 if act == "LEFT" else 1
            if choice in ("avatar", "output") and act != "ENTER":
                continue  # ←/→ no abre ventanas: solo cambia valores
            if choice == "avatar":
                self._choose_default_avatar()
            elif choice == "output":
                self._edit_output_path()
            elif choice == "scenes":
                if self._video_targets and not self._ui.confirm(
                    "Cambiar los cortes de plano borra la selección de personajes. ¿Seguir?",
                    default=False,
                ):
                    continue
                vs.detect_scenes = not vs.detect_scenes
                self._video_shots = None
                self._video_targets = None
            elif choice == "mstride":
                vs.mask_stride = _cycle_val(_MASK_STRIDES, vs.mask_stride, step)
            elif choice == "istride":
                vs.inpaint_stride = _cycle_val(_INPAINT_STRIDES, vs.inpaint_stride, step)
            elif choice == "ostride":
                vs.occlusion_stride = _cycle_val(_OCCLUSION_STRIDES, vs.occlusion_stride, step)
            elif choice == "tint":
                vs.tint_strength = _cycle_val(_TINT_CHOICES, vs.tint_strength, step)
            elif choice == "margin":
                vs.scale_margin = _cycle_val(_MARGIN_CHOICES, vs.scale_margin, step)
            elif choice == "mouth":
                vs.use_mouth_motion = not vs.use_mouth_motion
            elif choice == "gpu":
                if act in ("LEFT", "RIGHT"):
                    self.settings.prefer_gpu = not self.settings.prefer_gpu
                else:
                    self.action_gpu()
            elif choice == "force":
                vs.force_retrack = not vs.force_retrack

    def _build_swap_config(self) -> Any:
        from curituber.video.contracts import VideoSwapConfig

        vs = self._vs()
        return VideoSwapConfig(
            mode="head" if vs.mode == "head" else "body",
            prefer_gpu=self.settings.prefer_gpu,
            use_mouth_motion=vs.use_mouth_motion,
            detect_scenes=vs.detect_scenes,
            force_retrack=vs.force_retrack,
            mask_stride=vs.mask_stride,
            inpaint_background=vs.inpaint_background,
            inpaint_stride=vs.inpaint_stride,
            enable_occlusion=vs.enable_occlusion,
            occlusion_stride=vs.occlusion_stride,
            tint_strength=vs.tint_strength,
            scale_margin=vs.scale_margin,
        )

    def _estimate_text(self, cfg: Any, targets: list[Any] | None, preview_frames: int) -> str | None:
        """«≈ 12 min con la CPU» (None si aún no se puede estimar)."""
        from curituber.app.gpu_setup import gpu_status
        from curituber.app.progress_ui import format_duration
        from curituber.video.contracts import TargetSpec, clip_shots
        from curituber.video.pipeline import estimate_swap_seconds

        meta, shots, job = self._video_meta, self._video_shots, self._video_job
        if meta is None or not shots or job is None:
            return None
        if preview_frames > 0:
            shots = clip_shots(shots, preview_frames)
            job = job.preview_job(preview_frames)
        tgts = list(targets) if targets else [
            TargetSpec(target_id=0, shot_index=s.index, avatar_glb=Path("auto.glb"), mode=cfg.mode)
            for s in shots
        ]
        status = gpu_status()
        on_gpu = bool(cfg.prefer_gpu and status.using_gpu)
        secs = estimate_swap_seconds(job, meta, shots, tgts, cfg, gpu=on_gpu)
        where = "con la gráfica" if on_gpu else "con la CPU"
        text = f"≈ {format_duration(secs)} {where} (aprox.)"
        if not on_gpu and cfg.prefer_gpu and status.can_enable:
            gpu_secs = estimate_swap_seconds(job, meta, shots, tgts, cfg, gpu=True)
            text += f" · con la gráfica ≈ {format_duration(gpu_secs)} (actívala en «Gráfica»)"
        return text

    def _run_swap(self, *, preview: bool) -> None:
        """Genera el video completo o la vista previa con barra de progreso y cancelación."""
        vs = self._vs()
        if vs.video_path is None and not self._pick_video_file():
            return
        assert vs.video_path is not None
        if self._video_shots is None and not self._load_clip(vs.video_path):
            return

        if not self._video_targets:
            mode_pick, _ = self._screen(
                "Sin personajes seleccionados",
                [
                    "No has marcado a quién reemplazar en el clip.",
                    self._ui.dim("El modo automático cambia a 1 personaje por plano y no borra el fondo."),
                ],
                [
                    MenuItem("pick", "Abrir selector de personajes", key="1", hint="recomendado"),
                    MenuItem("auto", "Seguir en modo automático", key="2"),
                    *back_items(label="Cancelar"),
                ],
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

        from curituber.app.progress_ui import format_duration
        from curituber.video.pipeline import preview_frame_count, swap_video

        cfg = self._build_swap_config()
        preview_frames = 0
        if preview:
            preview_frames = preview_frame_count(self._video_meta, _PREVIEW_SECONDS)
            output = vs.video_path.with_name(f"{vs.video_path.stem}_curi_preview.mp4")
        else:
            if not vs.output_custom or vs.output_path is None:
                vs.output_path = _auto_output_path(vs.video_path)
            elif vs.output_path.exists() and not self._ui.confirm(
                f"{vs.output_path.name} ya existe. ¿Sobrescribirlo?", default=False
            ):
                self._set_status("warn", "No se generó el video (la salida ya existía).")
                return
            output = vs.output_path

        estimate = self._estimate_text(cfg, targets, preview_frames)
        info = [info_line(self._ui, "Salida", str(output))]
        if preview:
            info.append(info_line(self._ui, "Tramo", f"primeros {_PREVIEW_SECONDS:.0f} s del clip"))
        if estimate:
            info.append(info_line(self._ui, "Tiempo", estimate))
        info.append(self._ui.dim("Si cancelas, lo ya calculado queda guardado para la próxima vez."))
        clip = vs.video_path
        default_glb = self.settings.active_glb
        res = self._run_task(
            "Vista previa" if preview else "Generar video",
            info,
            lambda progress, cancel: swap_video(
                clip,
                output,
                glb_path=None if targets else default_glb,
                targets=targets,
                config=cfg,
                cache_dir=self.cache_dir,
                models_dir=self.models_dir,
                on_status=lambda msg: progress.message(f"  · {msg}"),
                on_stage_progress=progress,
                cancel_event=cancel,
                preview_frames=preview_frames,
            ),
            cancelled_text="Generación cancelada. Lo ya calculado queda en caché.",
        )
        if res is None:
            return
        if not preview:
            vs.force_retrack = False
        vs.last_output = res.output_path
        self._set_status(
            "ok",
            f"{'Vista previa' if preview else 'Listo'}: {res.output_path} "
            f"({res.frames_rendered} frames · {format_duration(res.elapsed_s)})",
        )
        if preview and self._ui.real_terminal:
            open_with_default_app(res.output_path)

    def _generate_video(self) -> None:
        self._run_swap(preview=False)

    def _preview_video(self) -> None:
        self._run_swap(preview=True)

    def _open_last_output(self) -> None:
        vs = self._vs()
        out = vs.last_output
        if out is None or not out.is_file():
            self._set_status("warn", "Todavía no hay ningún video generado en esta sesión.")
            return
        if open_with_default_app(out):
            self._set_status("ok", f"Abriendo {out.name}...")
        else:
            self._set_status("warn", f"No se pudo abrir automáticamente. Está en: {out}")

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
                menu_section("PASOS"),
                MenuItem("pick_clip", "Elegir clip", key="1", hint="pegar o escribir ruta"),
                MenuItem("select", "Seleccionar personajes", key="2", hint="clics, modo y avatar"),
                MenuItem(
                    "preview", "Vista previa rápida", key="3", hint=f"opcional · primeros {_PREVIEW_SECONDS:.0f} s"
                ),
                MenuItem("run", "Generar video", key="4", hint="exportar MP4 con audio"),
            ]
            if vs.last_output is not None:
                options.append(MenuItem("open", "Abrir video generado", key="a", hint=vs.last_output.name))
            options += [
                menu_section("OPCIONES"),
                setting_item("mode", "Modo", mode_lbl, key="5"),
                setting_item(
                    "inpaint", "Fondo", "borrar (LaMa)" if vs.inpaint_background else "mantener", key="6"
                ),
                setting_item("occlusion", "Oclusiones", yes_no(vs.enable_occlusion), key="7"),
                setting_item("gpu", "Gráfica", self._gpu_menu_label(), key="g", hint="Enter detalles"),
                MenuItem("more", "Más opciones", key="8", hint="salida, pasos, tinte, escala"),
                *back_items(MenuItem("clear_cache", "Limpiar caché de videos", key="l", hint=cache_hint)),
            ]
            choice, act = self._screen(
                "Reemplazar en video", self._video_context(), options, current=cur_val, settings=True
            )
            if choice in (None, "back"):
                return
            cur_val = choice
            step = -1 if act == "LEFT" else 1
            if choice in _ACTION_ROWS and act != "ENTER":
                continue  # ←/→ solo cambian valores: no abren ventanas ni empiezan nada
            if choice == "pick_clip":
                if self._pick_video_file():
                    cur_val = "select" if not self._video_targets else "run"
            elif choice == "select":
                if self._select_video_targets():
                    cur_val = "run"
            elif choice == "run":
                self._generate_video()
            elif choice == "preview":
                self._preview_video()
            elif choice == "open":
                self._open_last_output()
            elif choice == "gpu":
                if act in ("LEFT", "RIGHT"):
                    self.settings.prefer_gpu = not self.settings.prefer_gpu
                else:
                    self.action_gpu()
            elif choice == "mode":
                new_mode = cycle(_MODE_CHOICES, vs.mode, step)
                if self._video_targets:
                    modes = {t.mode for t in self._video_targets}
                    new_m = "head" if new_mode == "head" else "body"
                    if len(modes) > 1 and not self._ui.confirm(
                        f"Los personajes tienen modos distintos. ¿Poner todos en «{_MODE_LABELS[new_m]}»?",
                        default=False,
                    ):
                        continue
                    self._video_targets = [replace(t, mode=new_m) for t in self._video_targets]
                vs.mode = new_mode
            elif choice == "inpaint":
                vs.inpaint_background = not vs.inpaint_background
            elif choice == "occlusion":
                vs.enable_occlusion = not vs.enable_occlusion
            elif choice == "more":
                self._video_more_options()
            elif choice == "clear_cache":
                self._clear_video_cache()
