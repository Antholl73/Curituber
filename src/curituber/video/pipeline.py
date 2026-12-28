"""Orquestador ligero del pipeline de reemplazo de personajes en video.

No importa ONNX Runtime ni ModernGL al importarse: las fases neurales se ejecutan en
subprocesos efímeros (`curituber.video._worker`) para mantener el pico de VRAM <= 2.5 GB.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from curituber.assets.mannequin import ensure_default_mannequin
from curituber.avatar.pipeline import build_or_load_avatar
from curituber.video.contracts import (
    CharacterTrack,
    Shot,
    TargetSpec,
    VideoMeta,
    VideoSwapConfig,
    VideoSwapResult,
)
from curituber.video.io import probe_video
from curituber.video.job import VideoJob, compute_job_dir
from curituber.video.scenes import detect_shots


class VideoWorkerError(RuntimeError):
    """Falló una fase neural ejecutada en subproceso."""

    def __init__(self, message: str, details: str = "") -> None:
        super().__init__(message)
        self.details = details


def _prompts_sig(target: TargetSpec, shot: Shot) -> str:
    """Firma pura sin importar `segmentation.py` ni ONNX en el proceso principal."""
    payload = {
        "shot": [shot.index, shot.start_frame, shot.end_frame],
        "init_frame": target.init_frame,
        "prompts": [[round(p.x, 4), round(p.y, 4), bool(p.positive)] for p in target.prompts],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _run_worker(cmd: list[str]) -> None:
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            **kwargs,  # type: ignore[arg-type]
        )
    except subprocess.CalledProcessError as exc:
        output = "\n".join(part for part in (exc.stdout, exc.stderr) if part).strip()
        lines = output.splitlines()
        if exc.returncode == -9:
            reason = "el sistema cerró el proceso por falta de memoria (SIGKILL)"
        else:
            reason = lines[-1] if lines else f"código de salida {exc.returncode}"
        raise VideoWorkerError(f"Error en worker de video: {reason}", output) from exc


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


def analyze_video_shots(
    video_path: Path,
    *,
    cache_dir: Path | None = None,
    detect_scenes: bool = True,
    scene_threshold: float = 0.42,
    max_frames: int = 0,
    force: bool = False,
) -> tuple[VideoMeta, list[Shot], VideoJob]:
    """Lee metadatos del video y detecta (o recupera de caché) los cortes de plano."""
    src = Path(video_path).resolve()
    meta = probe_video(src)
    job = VideoJob(compute_job_dir(src, cache_dir=cache_dir))
    job.save_meta(meta)

    limit = min(meta.frame_count, max_frames) if max_frames > 0 else meta.frame_count
    cached = None if force else job.load_shots()
    if cached is not None and cached and cached[-1].end_frame == limit:
        return meta, cached, job

    if detect_scenes:
        shots = detect_shots(src, threshold=scene_threshold, max_frames=max_frames)
    else:
        shots = [Shot(index=0, start_frame=0, end_frame=limit)]
    job.save_shots(shots)
    return meta, shots, job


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
) -> VideoSwapResult:
    """Ejecuta el pipeline completo de reemplazo de personaje en un video y exporta MP4."""
    t0 = time.perf_counter()
    cfg = config or VideoSwapConfig()
    src = Path(video_path).resolve()
    dst = (
        Path(output_path)
        if output_path is not None
        else src.with_name(f"{src.stem}_curi.mp4")
    )

    if on_status is not None:
        on_status("Analizando video y cortes de plano...")
    meta, shots, job = analyze_video_shots(
        src,
        cache_dir=cache_dir,
        detect_scenes=cfg.detect_scenes,
        scene_threshold=cfg.scene_threshold,
        max_frames=cfg.max_frames,
    )

    if targets is None:
        avatar = _resolve_avatar_glb(glb_path, image_path, cache_dir=cache_dir, models_dir=models_dir)
        active_targets = [
            TargetSpec(target_id=0, shot_index=s.index, avatar_glb=avatar, mode=cfg.mode)
            for s in shots
        ]
    else:
        active_targets = list(targets)
    job.save_targets(active_targets)

    # 1. Fase de segmentación (SAM 2.1 Tiny en subproceso dedicado) si hay objetivos con clics.
    shots_by_idx = {s.index: s for s in shots}
    missing_masks = [
        t
        for t in active_targets
        if t.prompts
        and t.shot_index in shots_by_idx
        and (
            cfg.force_retrack
            or not job.mask_matches(t.shot_index, t.target_id, _prompts_sig(t, shots_by_idx[t.shot_index]))
        )
    ]
    if missing_masks:
        if on_status is not None:
            on_status(
                f"Segmentando {len(missing_masks)} personaje(s) con SAM 2.1 Tiny (ONNX)..."
            )
        seg_cmd = [
            sys.executable,
            "-m",
            "curituber.video._worker",
            "segment",
            "--video",
            str(src),
            "--job-dir",
            str(job.root),
            "--mask-stride",
            str(max(0, int(cfg.mask_stride))),
        ]
        if models_dir is not None:
            seg_cmd.extend(["--models-dir", str(models_dir)])
        if not cfg.prefer_gpu:
            seg_cmd.append("--cpu-only")
        if cfg.force_retrack:
            seg_cmd.append("--force")

        if isolate_process:
            _run_worker(seg_cmd)
        else:
            from curituber.video._worker import main as worker_main

            worker_main(seg_cmd[3:])

    # 2. Fase de borrado de fondo (mediana temporal + LaMa ONNX en subproceso dedicado).
    clean_bg_by_shot: dict[int, Path] = {}
    if cfg.inpaint_background:
        body_shots: dict[int, list[TargetSpec]] = {}
        for t in active_targets:
            if t.mode == "body" and t.prompts and t.shot_index in shots_by_idx:
                if job.mask_path(t.shot_index, t.target_id).is_file():
                    body_shots.setdefault(t.shot_index, []).append(t)

        shot_sigs: dict[int, str] = {}
        missing_inpaint: list[int] = []
        for s_idx, tgts in sorted(body_shots.items()):
            sigs = [_prompts_sig(t, shots_by_idx[s_idx]) for t in sorted(tgts, key=lambda x: x.target_id)]
            sig = hashlib.sha1(json.dumps(sigs).encode("utf-8")).hexdigest()[:16]
            shot_sigs[s_idx] = sig
            if cfg.force_retrack or not job.clean_bg_matches(s_idx, sig):
                missing_inpaint.append(s_idx)

        if missing_inpaint:
            if on_status is not None:
                on_status(
                    f"Borrando personajes del fondo en {len(missing_inpaint)} plano(s) (LaMa ONNX)..."
                )
            inp_cmd = [
                sys.executable,
                "-m",
                "curituber.video._worker",
                "inpaint",
                "--video",
                str(src),
                "--job-dir",
                str(job.root),
                "--inpaint-stride",
                str(max(0, int(cfg.inpaint_stride))),
            ]
            if models_dir is not None:
                inp_cmd.extend(["--models-dir", str(models_dir)])
            if not cfg.prefer_gpu:
                inp_cmd.append("--cpu-only")
            if cfg.force_retrack:
                inp_cmd.append("--force")

            if isolate_process:
                _run_worker(inp_cmd)
            else:
                from curituber.video._worker import main as worker_main

                worker_main(inp_cmd[3:])

        for s_idx, sig in shot_sigs.items():
            if job.clean_bg_matches(s_idx, sig):
                clean_bg_by_shot[s_idx] = job.clean_bg_path(s_idx)

    # 3. Comprobar si todos los tracks ya existen en caché (permite cambiar de avatar en segundos).
    missing_tracks = [
        t
        for t in active_targets
        if cfg.force_retrack or not job.track_path(t.shot_index, t.target_id).is_file()
    ]
    cached_tracks = (not missing_tracks) and (not missing_masks)

    if missing_tracks:
        if on_status is not None:
            on_status(f"Extrayendo poses 2D en {len(shots)} plano(s) con RTMPose Human-Art...")
        cmd = [
            sys.executable,
            "-m",
            "curituber.video._worker",
            "pose",
            "--video",
            str(src),
            "--job-dir",
            str(job.root),
        ]
        if models_dir is not None:
            cmd.extend(["--models-dir", str(models_dir)])
        if not cfg.prefer_gpu:
            cmd.append("--cpu-only")
        if cfg.use_audio_lipsync:
            cmd.append("--audio-lipsync")
        if cfg.force_retrack:
            cmd.append("--force")

        if isolate_process:
            _run_worker(cmd)
        else:
            from curituber.video._worker import main as worker_main

            worker_main(cmd[3:])

    # 4. Fase de oclusiones de primer plano (Depth Anything V2 Small en subproceso dedicado).
    occlusions_by_key: dict[tuple[int, int], tuple] = {}
    if cfg.enable_occlusion:
        masked_shots: dict[int, list[TargetSpec]] = {}
        for t in active_targets:
            if t.prompts and t.shot_index in shots_by_idx:
                if job.mask_path(t.shot_index, t.target_id).is_file():
                    masked_shots.setdefault(t.shot_index, []).append(t)

        occ_sigs: dict[int, str] = {}
        missing_occ: list[int] = []
        for s_idx, tgts in sorted(masked_shots.items()):
            ordered_t = sorted(tgts, key=lambda x: x.target_id)
            payload = [[t.target_id, t.mode, _prompts_sig(t, shots_by_idx[s_idx])] for t in ordered_t]
            sig = hashlib.sha1(json.dumps(payload).encode("utf-8")).hexdigest()[:16]
            occ_sigs[s_idx] = sig
            if cfg.force_retrack or not all(job.occlusion_matches(s_idx, t.target_id, sig) for t in ordered_t):
                missing_occ.append(s_idx)

        if missing_occ:
            if on_status is not None:
                on_status(
                    f"Calculando oclusiones de primer plano en {len(missing_occ)} plano(s) (Depth V2)..."
                )
            occ_cmd = [
                sys.executable,
                "-m",
                "curituber.video._worker",
                "occlusion",
                "--video",
                str(src),
                "--job-dir",
                str(job.root),
                "--occlusion-stride",
                str(max(0, int(cfg.occlusion_stride))),
            ]
            if models_dir is not None:
                occ_cmd.extend(["--models-dir", str(models_dir)])
            if not cfg.prefer_gpu:
                occ_cmd.append("--cpu-only")
            if cfg.force_retrack:
                occ_cmd.append("--force")

            if isolate_process:
                _run_worker(occ_cmd)
            else:
                from curituber.video._worker import main as worker_main

                worker_main(occ_cmd[3:])

        for s_idx, tgts in masked_shots.items():
            sig = occ_sigs[s_idx]
            for t in tgts:
                if job.occlusion_matches(s_idx, t.target_id, sig):
                    loaded_occ = job.load_occlusion(s_idx, t.target_id)
                    if loaded_occ is not None:
                        occlusions_by_key[(s_idx, t.target_id)] = loaded_occ

    tracks_by_key: dict[tuple[int, int], CharacterTrack] = {}
    targets_by_shot: dict[int, list[TargetSpec]] = {}
    for tgt in active_targets:
        targets_by_shot.setdefault(tgt.shot_index, []).append(tgt)
        tr = job.load_track(tgt.shot_index, tgt.target_id)
        if tr is not None:
            tracks_by_key[(tgt.shot_index, tgt.target_id)] = tr

    if on_status is not None:
        on_status("Renderizando avatar 3D y exportando MP4 con audio...")
    from curituber.video.compositor import render_video_swap

    frames_rendered = render_video_swap(
        meta,
        shots,
        targets_by_shot,
        tracks_by_key,
        dst,
        cfg,
        clean_bg_by_shot=clean_bg_by_shot or None,
        occlusions_by_key=occlusions_by_key or None,
        on_progress=on_progress,
    )

    return VideoSwapResult(
        output_path=dst,
        job_dir=job.root,
        meta=meta,
        shots=tuple(shots),
        frames_rendered=frames_rendered,
        elapsed_s=time.perf_counter() - t0,
        cached_tracks=cached_tracks,
    )
