"""Orquestador ligero del pipeline de reemplazo de personajes en video.

No importa ONNX Runtime ni ModernGL al importarse: las fases neurales se ejecutan en
subprocesos efímeros (`curituber.video._worker`) para mantener el pico de VRAM <= 2.5 GB.

Cada fase informa de su avance (`on_stage_progress`, con `ProgressEvent`) y se puede cancelar
con `cancel_event` o Ctrl+C: el subproceso se corta y no quedan archivos a medias.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from curituber.assets.mannequin import ensure_default_mannequin
from curituber.avatar.pipeline import build_or_load_avatar
from curituber.video.contracts import (
    CharacterTrack,
    ProgressEvent,
    Shot,
    TargetSpec,
    VideoCancelled,
    VideoMeta,
    VideoSwapConfig,
    VideoSwapResult,
    clip_shots,
    prompts_signature,
)
from curituber.video.io import probe_video
from curituber.video.job import VideoJob, compute_job_dir
from curituber.video.scenes import detect_shots

__all__ = [
    "VideoCancelled",
    "VideoWorkerError",
    "analyze_video_shots",
    "estimate_swap_seconds",
    "preview_frame_count",
    "swap_video",
]

_PROGRESS_PREFIX = "@@progress "


class VideoWorkerError(RuntimeError):
    """Falló una fase neural ejecutada en subproceso."""

    def __init__(self, message: str, details: str = "") -> None:
        super().__init__(message)
        self.details = details


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise VideoCancelled("Generación de video cancelada.")


def _stop_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    except OSError:
        pass


def _run_worker(
    cmd: list[str],
    *,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Ejecuta una fase en subproceso leyendo su avance en vivo (`@@progress hechos total`)."""
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    # Sin búfer: stdout y stderr llegan en orden, así la última línea es el error real.
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        [*cmd, "--progress"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        **kwargs,  # type: ignore[arg-type]
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def _pump() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            lines.put(raw)
        lines.put(None)

    reader = threading.Thread(target=_pump, name="curi-worker-output", daemon=True)
    reader.start()
    output: deque[str] = deque(maxlen=400)
    try:
        while True:
            _check_cancel(cancel_event)
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith(_PROGRESS_PREFIX):
                parts = line[len(_PROGRESS_PREFIX) :].split()
                if on_progress is not None and len(parts) == 2:
                    try:
                        done, total = int(parts[0]), int(parts[1])
                    except ValueError:
                        continue
                    on_progress(done, total)
                continue
            output.append(line.rstrip("\n"))
        rc = proc.wait()
    except KeyboardInterrupt as exc:
        _stop_process(proc)
        raise VideoCancelled("Generación de video cancelada (Ctrl+C).") from exc
    except BaseException:
        _stop_process(proc)
        raise
    finally:
        reader.join(timeout=2)
        if proc.stdout is not None:
            proc.stdout.close()

    if rc != 0:
        text = "\n".join(output).strip()
        out_lines = text.splitlines()
        if rc in (-9, 137):
            reason = "el sistema cerró el proceso por falta de memoria (SIGKILL)"
        else:
            reason = out_lines[-1] if out_lines else f"código de salida {rc}"
        raise VideoWorkerError(f"Error en worker de video: {reason}", text)


def _resolve_avatar_glb(
    glb_path: Path | None,
    image_path: Path | None,
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
) -> Path:
    if image_path is not None:
        res = build_or_load_avatar(image_path, cache_dir=cache_dir, models_dir=models_dir)
        return res.glb_path
    if glb_path is not None:
        src = Path(glb_path)
        if not src.is_file():
            raise FileNotFoundError(f"No se encontró el avatar .glb: {src}")
        return src.resolve()
    return ensure_default_mannequin(cache_dir=cache_dir)


def _shots_params(detect_scenes: bool, scene_threshold: float, limit: int) -> dict[str, object]:
    return {
        "detect_scenes": bool(detect_scenes),
        "scene_threshold": round(float(scene_threshold), 4) if detect_scenes else None,
        "limit": int(limit),
    }


def analyze_video_shots(
    video_path: Path,
    *,
    cache_dir: Path | None = None,
    detect_scenes: bool = True,
    scene_threshold: float = 0.42,
    max_frames: int = 0,
    force: bool = False,
) -> tuple[VideoMeta, list[Shot], VideoJob]:
    """Lee metadatos del video y detecta (o recupera de caché) los cortes de plano.

    El caché de planos solo se reutiliza si se detectó con los mismos ajustes (detección
    activada o no, umbral y límite de frames).
    """
    src = Path(video_path).resolve()
    meta = probe_video(src)
    job = VideoJob(compute_job_dir(src, cache_dir=cache_dir))
    job.save_meta(meta)

    limit = min(meta.frame_count, max_frames) if max_frames > 0 else meta.frame_count
    params = _shots_params(detect_scenes, scene_threshold, limit)
    cached = None if force else job.load_shots()
    if cached and cached[-1].end_frame == limit and job.load_shots_params() == params:
        return meta, cached, job

    if detect_scenes:
        shots = detect_shots(src, threshold=scene_threshold, max_frames=max_frames)
    else:
        shots = [Shot(index=0, start_frame=0, end_frame=limit)]
    job.save_shots(shots, params)
    return meta, shots, job


def preview_frame_count(meta: VideoMeta, seconds: float = 5.0) -> int:
    """Frames de una vista previa de `seconds` segundos (al menos 1 s de video)."""
    return max(int(round(meta.fps)), int(round(meta.fps * max(1.0, float(seconds)))))


def _prepare_preview(
    job: VideoJob,
    meta: VideoMeta,
    shots: list[Shot],
    targets: list[TargetSpec],
    limit: int,
) -> tuple[VideoJob, list[Shot], list[TargetSpec], list[TargetSpec]]:
    """Trabajo aparte con los planos recortados a `[0, limit)`; devuelve también los descartados."""
    p_shots = clip_shots(shots, limit)
    p_job = job.preview_job(limit)
    p_job.ensure_dirs()
    p_job.save_meta(meta)
    p_job.save_shots(p_shots, {"preview_limit": int(limit)})
    by_idx = {s.index: s for s in p_shots}
    kept: list[TargetSpec] = []
    dropped: list[TargetSpec] = []
    for t in targets:
        shot = by_idx.get(t.shot_index)
        if shot is None:
            continue
        if t.prompts and t.init_frame is not None and int(t.init_frame) >= shot.end_frame:
            dropped.append(t)  # Se marcó en un frame que queda fuera de la vista previa
            continue
        kept.append(t)
    return p_job, p_shots, kept, dropped


@dataclass
class _PhasePlan:
    key: str
    label: str


# Costes medidos (segundos) en un portátil de 12 hilos sin GPU con video de 854×480.
# - SAM 2.1: codificar un keyframe y un paso de memoria por personaje (entrada fija 1024 px).
# - LaMa: un keyframe en cámara en movimiento (se pondera ~0.7 por planos de cámara fija).
# - Pose (RTMPose x2 + profundidad + manos), oclusiones y render: por frame y personaje/plano.
_COST_CPU = {
    "sam_encode": 1.36,
    "sam_step": 2.94,
    "lama_kf": 2.56 * 0.7,
    "pose_frame": 0.09,
    "occ_frame": 0.035,
    "render_frame": 0.03,
    "phase_start": 3.0,  # arrancar el subproceso y cargar el modelo de cada fase neural
}
# Mismas fases en una RTX 3050 Laptop (4 GB) con CUDA.
_COST_GPU = {
    "sam_encode": 0.17,
    "sam_step": 0.22,
    "lama_kf": 0.30 * 0.7,
    "pose_frame": 0.03,
    "occ_frame": 0.015,
    "render_frame": 0.03,
    "phase_start": 6.0,  # en CUDA crear la sesión tarda más que en CPU
}
_RES_REF_PIXELS = 854 * 480


def estimate_swap_seconds(
    job: VideoJob,
    meta: VideoMeta,
    shots: list[Shot],
    targets: list[TargetSpec],
    cfg: VideoSwapConfig,
    *,
    gpu: bool,
) -> float:
    """Estimación aproximada del tiempo de `swap_video` teniendo en cuenta lo que ya hay en caché."""
    cost = _COST_GPU if gpu else _COST_CPU
    px_scale = max(0.5, (meta.width * meta.height) / float(_RES_REF_PIXELS))
    by_idx = {s.index: s for s in shots}
    total = 0.0
    phases: set[str] = set()

    def _stride(requested: int, gpu_default: int, cpu_default: int) -> int:
        return int(requested) if int(requested) > 0 else (gpu_default if gpu else cpu_default)

    mask_stride = _stride(cfg.mask_stride, 1, 6)
    missing_mask_shots: set[int] = set()
    seg_by_shot: dict[int, int] = {}
    for t in targets:
        shot = by_idx.get(t.shot_index)
        if shot is None or not t.prompts:
            continue
        if cfg.force_retrack or not job.mask_matches(
            t.shot_index, t.target_id, prompts_signature(t, shot), stride=cfg.mask_stride
        ):
            seg_by_shot[t.shot_index] = seg_by_shot.get(t.shot_index, 0) + 1
            missing_mask_shots.add(t.shot_index)
    for s_idx, n_tgts in seg_by_shot.items():
        kfs = by_idx[s_idx].frame_count / mask_stride + 1
        total += kfs * (cost["sam_encode"] + n_tgts * cost["sam_step"])
        phases.add("segment")

    if cfg.inpaint_background:
        lama_stride = _stride(cfg.inpaint_stride, 3, 6)
        body_shots = {t.shot_index for t in targets if t.prompts and t.mode == "body" and t.shot_index in by_idx}
        bodies = job.body_targets_by_shot(shots, targets)
        for s_idx in body_shots:
            cached = (
                s_idx not in missing_mask_shots
                and s_idx in bodies
                and not cfg.force_retrack
                and job.clean_bg_matches(s_idx, job.clean_bg_sig_for(s_idx, bodies[s_idx], cfg.inpaint_stride))
            )
            if not cached:
                total += (by_idx[s_idx].frame_count / lama_stride + 1) * cost["lama_kf"]
                phases.add("inpaint")

    lipsync = bool(cfg.use_audio_lipsync and meta.has_audio)
    for t in targets:
        shot = by_idx.get(t.shot_index)
        if shot is None:
            continue
        if (
            cfg.force_retrack
            or t.shot_index in missing_mask_shots
            or not job.track_matches(t.shot_index, t.target_id, job.track_sig_for(t, shot, audio_lipsync=lipsync))
        ):
            total += shot.frame_count * cost["pose_frame"] * px_scale ** 0.5
            phases.add("pose")

    if cfg.enable_occlusion:
        masked = job.masked_targets_by_shot(shots, targets)
        occ_shots = {t.shot_index for t in targets if t.prompts and t.shot_index in by_idx}
        for s_idx in occ_shots:
            tgts = masked.get(s_idx, [])
            cached = (
                s_idx not in missing_mask_shots
                and bool(tgts)
                and not cfg.force_retrack
                and all(
                    job.occlusion_matches(s_idx, t.target_id, job.occlusion_sig_for(s_idx, tgts, cfg.occlusion_stride))
                    for t in tgts
                )
            )
            if not cached:
                total += by_idx[s_idx].frame_count * cost["occ_frame"]
                phases.add("occlusion")

    total += sum(s.frame_count for s in shots) * cost["render_frame"] * px_scale
    return total + len(phases) * cost["phase_start"]


def swap_video(
    video_path: Path,
    output_path: Path | None = None,
    *,
    glb_path: Path | None = None,
    image_path: Path | None = None,
    targets: list[TargetSpec] | None = None,
    config: VideoSwapConfig | None = None,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    isolate_process: bool = True,
    on_status: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_stage_progress: Callable[[ProgressEvent], None] | None = None,
    cancel_event: threading.Event | None = None,
    preview_frames: int = 0,
) -> VideoSwapResult:
    """Ejecuta el pipeline completo de reemplazo de personaje en un video y exporta MP4.

    - `on_progress(frame, total)`: avance del render final (compatibilidad).
    - `on_stage_progress(ProgressEvent)`: avance de cada fase (máscaras, fondo, poses...).
    - `cancel_event`: si se activa, corta la fase en curso y lanza `VideoCancelled`.
    - `preview_frames > 0`: solo procesa los primeros frames (vista previa rápida) en un
      trabajo de caché aparte, sin tocar el caché del render completo.
    """
    t0 = time.perf_counter()
    cfg = config or VideoSwapConfig()
    src = Path(video_path).resolve()
    dst = (
        Path(output_path)
        if output_path is not None
        else src.with_name(f"{src.stem}_curi.mp4")
    )

    def _status(msg: str) -> None:
        if on_status is not None:
            on_status(msg)

    _status("Analizando video y cortes de plano...")
    meta, shots, job = analyze_video_shots(
        src,
        cache_dir=cache_dir,
        detect_scenes=cfg.detect_scenes,
        scene_threshold=cfg.scene_threshold,
        max_frames=cfg.max_frames,
    )
    _check_cancel(cancel_event)

    if targets is None:
        avatar = _resolve_avatar_glb(glb_path, image_path, cache_dir=cache_dir, models_dir=models_dir)
        active_targets = [
            TargetSpec(target_id=0, shot_index=s.index, avatar_glb=avatar, mode=cfg.mode)
            for s in shots
        ]
    else:
        active_targets = list(targets)

    if preview_frames > 0 and shots:
        limit = min(int(preview_frames), shots[-1].end_frame)
        job, shots, active_targets, dropped = _prepare_preview(job, meta, shots, active_targets, limit)
        for t in dropped:
            _status(
                f"Vista previa: el personaje {t.target_id + 1} del plano {t.shot_index + 1} se marcó "
                "después de los primeros segundos y no aparece en ella."
            )
    job.save_targets(active_targets)

    shots_by_idx = {s.index: s for s in shots}
    worker_base = [sys.executable, "-m", "curituber.video._worker"]

    def _worker_args(stage: str, *extra: str) -> list[str]:
        args = [stage, "--video", str(src), "--job-dir", str(job.root), *extra]
        if models_dir is not None:
            args.extend(["--models-dir", str(models_dir)])
        if not cfg.prefer_gpu:
            args.append("--cpu-only")
        if cfg.force_retrack:
            args.append("--force")
        return args

    # Plan de fases (para "Fase k/N" y la barra de progreso).
    missing_masks = [
        t
        for t in active_targets
        if t.prompts
        and t.shot_index in shots_by_idx
        and (
            cfg.force_retrack
            or not job.mask_matches(
                t.shot_index,
                t.target_id,
                prompts_signature(t, shots_by_idx[t.shot_index]),
                stride=cfg.mask_stride,
            )
        )
    ]
    has_body = any(t.prompts and t.mode == "body" and t.shot_index in shots_by_idx for t in active_targets)
    has_masked = any(t.prompts and t.shot_index in shots_by_idx for t in active_targets)
    plan: list[_PhasePlan] = []
    if missing_masks:
        plan.append(_PhasePlan("segment", "Máscaras de personajes (SAM 2.1)"))
    if cfg.inpaint_background and has_body:
        plan.append(_PhasePlan("inpaint", "Borrado del fondo (LaMa)"))
    if active_targets:
        plan.append(_PhasePlan("pose", "Poses y manos (RTMPose)"))
    if cfg.enable_occlusion and has_masked:
        plan.append(_PhasePlan("occlusion", "Oclusiones (Depth V2)"))
    plan.append(_PhasePlan("render", "Render 3D y MP4"))
    phase_pos = {p.key: i + 1 for i, p in enumerate(plan)}

    def _phase_progress(key: str) -> Callable[[int, int], None]:
        label = next(p.label for p in plan if p.key == key)

        def _cb(done: int, total: int) -> None:
            _check_cancel(cancel_event)
            if on_stage_progress is not None:
                on_stage_progress(
                    ProgressEvent(phase_pos[key], len(plan), key, label, int(done), int(total))
                )

        return _cb

    def _run_stage(key: str, args: list[str]) -> None:
        _check_cancel(cancel_event)
        cb = _phase_progress(key)
        cb(0, 1)
        if isolate_process:
            _run_worker([*worker_base, *args], on_progress=cb, cancel_event=cancel_event)
        else:
            from curituber.video._worker import main as worker_main

            try:
                worker_main(args, on_progress=cb)
            except KeyboardInterrupt as exc:
                raise VideoCancelled("Generación de video cancelada (Ctrl+C).") from exc

    # 1. Segmentación (SAM 2.1 Tiny en subproceso dedicado) si hay objetivos con clics.
    if missing_masks:
        _status(f"Segmentando {len(missing_masks)} personaje(s) con SAM 2.1 Tiny (ONNX)...")
        _run_stage("segment", _worker_args("segment", "--mask-stride", str(max(0, int(cfg.mask_stride)))))

    # 2. Borrado de fondo (mediana temporal + LaMa ONNX en subproceso dedicado).
    clean_bg_by_shot: dict[int, Path] = {}
    if cfg.inpaint_background:
        body_shots = job.body_targets_by_shot(shots, active_targets)
        shot_sigs = {
            s_idx: job.clean_bg_sig_for(s_idx, tgts, cfg.inpaint_stride)
            for s_idx, tgts in body_shots.items()
        }
        missing_inpaint = [
            s_idx
            for s_idx, sig in sorted(shot_sigs.items())
            if cfg.force_retrack or not job.clean_bg_matches(s_idx, sig)
        ]
        if missing_inpaint:
            _status(f"Borrando personajes del fondo en {len(missing_inpaint)} plano(s) (LaMa ONNX)...")
            _run_stage(
                "inpaint",
                _worker_args("inpaint", "--inpaint-stride", str(max(0, int(cfg.inpaint_stride)))),
            )
        for s_idx, sig in shot_sigs.items():
            if job.clean_bg_matches(s_idx, sig) and job.clean_bg_path(s_idx).is_file():
                clean_bg_by_shot[s_idx] = job.clean_bg_path(s_idx)

    # 3. Poses: solo las que faltan o no coinciden con su plano, máscara y lip-sync actuales.
    lipsync = bool(cfg.use_audio_lipsync and meta.has_audio)
    missing_tracks = [
        t
        for t in active_targets
        if t.shot_index in shots_by_idx
        and (
            cfg.force_retrack
            or not job.track_matches(
                t.shot_index,
                t.target_id,
                job.track_sig_for(t, shots_by_idx[t.shot_index], audio_lipsync=lipsync),
            )
        )
    ]
    cached_tracks = (not missing_tracks) and (not missing_masks)

    if missing_tracks:
        n_shots = len({t.shot_index for t in missing_tracks})
        _status(f"Extrayendo poses 2D en {n_shots} plano(s) con RTMPose Human-Art...")
        pose_args = _worker_args("pose")
        if cfg.use_audio_lipsync:
            pose_args.append("--audio-lipsync")
        _run_stage("pose", pose_args)

    # 4. Oclusiones de primer plano (Depth Anything V2 Small en subproceso dedicado).
    occ_ready: set[tuple[int, int]] = set()
    if cfg.enable_occlusion:
        masked_shots = job.masked_targets_by_shot(shots, active_targets)
        occ_sigs = {
            s_idx: job.occlusion_sig_for(s_idx, tgts, cfg.occlusion_stride)
            for s_idx, tgts in masked_shots.items()
        }
        missing_occ = [
            s_idx
            for s_idx, tgts in sorted(masked_shots.items())
            if cfg.force_retrack
            or not all(job.occlusion_matches(s_idx, t.target_id, occ_sigs[s_idx]) for t in tgts)
        ]
        if missing_occ:
            _status(f"Calculando oclusiones de primer plano en {len(missing_occ)} plano(s) (Depth V2)...")
            _run_stage(
                "occlusion",
                _worker_args("occlusion", "--occlusion-stride", str(max(0, int(cfg.occlusion_stride)))),
            )
        for s_idx, tgts in masked_shots.items():
            for t in tgts:
                if job.occlusion_matches(s_idx, t.target_id, occ_sigs[s_idx]):
                    occ_ready.add((s_idx, t.target_id))

    tracks_by_key: dict[tuple[int, int], CharacterTrack] = {}
    targets_by_shot: dict[int, list[TargetSpec]] = {}
    for tgt in active_targets:
        targets_by_shot.setdefault(tgt.shot_index, []).append(tgt)
        tr = job.load_track(tgt.shot_index, tgt.target_id)
        if tr is not None:
            tracks_by_key[(tgt.shot_index, tgt.target_id)] = tr

    _check_cancel(cancel_event)
    _status("Renderizando avatar 3D y exportando MP4 con audio...")
    from curituber.video.compositor import render_video_swap

    render_cb = _phase_progress("render")

    def _render_progress(done: int, total: int) -> None:
        render_cb(done, total)
        if on_progress is not None:
            on_progress(done, total)

    def _load_occ(s_idx: int, tid: int) -> tuple | None:
        return job.load_occlusion(s_idx, tid) if (s_idx, tid) in occ_ready else None

    render_cb(0, max(1, sum(s.frame_count for s in shots)))
    try:
        frames_rendered = render_video_swap(
            meta,
            shots,
            targets_by_shot,
            tracks_by_key,
            dst,
            cfg,
            clean_bg_by_shot=clean_bg_by_shot or None,
            occlusion_loader=_load_occ,
            on_progress=_render_progress,
        )
    except KeyboardInterrupt as exc:
        raise VideoCancelled("Generación de video cancelada (Ctrl+C).") from exc

    return VideoSwapResult(
        output_path=dst,
        job_dir=job.root,
        meta=meta,
        shots=tuple(shots),
        frames_rendered=frames_rendered,
        elapsed_s=time.perf_counter() - t0,
        cached_tracks=cached_tracks,
    )
