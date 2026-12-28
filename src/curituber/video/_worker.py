"""Subproceso efímero para fases neurales de video (garantiza liberar el 100 % de VRAM).

Con `--progress` escribe líneas `@@progress <hechos> <total>` en stdout para que el proceso
principal muestre una barra con ETA; ejecutado en proceso, `main(argv, on_progress=...)` recibe
el mismo avance por callback.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
from pathlib import Path
import time

from curituber.assets.models import MODEL_SPECS, SAM21_MODEL_KEYS, ensure_models, get_models_dir
from curituber.video.contracts import TargetSpec, prompts_signature
from curituber.video.depth import enrich_track_with_depth
from curituber.video.hand_track import enrich_track_with_hands
from curituber.video.io import extract_audio_mouth_envelope
from curituber.video.job import VideoJob
from curituber.video.pose_track import extract_shot_pose_track

ProgressFn = Callable[[int, int], None]


class _Progress:
    """Avance acumulado de una fase (en frames), con límite de ~4 avisos por segundo."""

    def __init__(self, total: int, callback: ProgressFn | None, to_stdout: bool) -> None:
        self.total = max(1, int(total))
        self._cb = callback
        self._stdout = to_stdout
        self._base = 0.0
        self._last_t = 0.0
        self._last_done = -1

    def _emit(self, done: int, *, force: bool = False) -> None:
        done = max(0, min(self.total, done))
        now = time.monotonic()
        if not force and (done == self._last_done or now - self._last_t < 0.25):
            return
        self._last_t = now
        self._last_done = done
        if self._stdout:
            print(f"@@progress {done} {self.total}", flush=True)
        if self._cb is not None:
            self._cb(done, self.total)

    def start(self) -> None:
        self._emit(0, force=True)

    def part(self, weight: float, frac: float) -> None:
        """Avance dentro de un trozo de `weight` frames (`frac` en 0..1)."""
        self._emit(int(self._base + weight * max(0.0, min(1.0, frac))))

    def advance(self, weight: float) -> None:
        """Da por terminado un trozo de `weight` frames."""
        self._base += weight
        self._emit(int(self._base), force=True)

    def finish(self) -> None:
        self._emit(self.total, force=True)


def _job_inputs(args: argparse.Namespace, *, need_meta: bool) -> tuple:
    job = VideoJob(args.job_dir)
    meta = job.load_meta()
    shots = job.load_shots()
    targets = job.load_targets()
    if shots is None or targets is None or (need_meta and meta is None):
        raise RuntimeError(f"Trabajo de video incompleto en {args.job_dir}")
    return job, meta, shots, targets


def _run_segment_stage(args: argparse.Namespace, on_progress: ProgressFn | None) -> int:
    from curituber.video.segmentation import Sam21VideoSegmenter

    job, _, shots, targets = _job_inputs(args, need_meta=False)

    shots_by_idx = {s.index: s for s in shots}
    pending_by_shot: dict[int, list[TargetSpec]] = {}
    for tgt in targets:
        if not tgt.prompts:
            continue
        shot = shots_by_idx.get(tgt.shot_index)
        if shot is None:
            continue
        sig = prompts_signature(tgt, shot)
        if not args.force and job.mask_matches(
            tgt.shot_index, tgt.target_id, sig, stride=args.mask_stride
        ):
            continue
        pending_by_shot.setdefault(tgt.shot_index, []).append(tgt)

    if not pending_by_shot:
        return 0

    if not args.no_download:
        ensure_models(keys=list(SAM21_MODEL_KEYS), models_dir=args.models_dir)

    prog = _Progress(
        sum(shots_by_idx[i].frame_count for i in pending_by_shot), on_progress, args.progress
    )
    prog.start()
    with Sam21VideoSegmenter(args.models_dir, prefer_gpu=not args.cpu_only) as seg:
        for s_idx in sorted(pending_by_shot):
            shot = shots_by_idx[s_idx]
            tgts = pending_by_shot[s_idx]
            weight = float(shot.frame_count)
            seg.track_shot(
                args.video,
                shot,
                tgts,
                job.masks_dir,
                stride=args.mask_stride,
                on_progress=lambda d, t, w=weight: prog.part(w, d / max(1, t)),
            )
            # Invalidar tracks antiguos de estos objetivos para que RTMPose use las nuevas máscaras.
            for tgt in tgts:
                job.track_path(tgt.shot_index, tgt.target_id).unlink(missing_ok=True)
            prog.advance(weight)
    prog.finish()
    return 0


def _run_inpaint_stage(args: argparse.Namespace, on_progress: ProgressFn | None) -> int:
    from curituber.video.inpaint import HybridVideoInpainter

    job, meta, shots, targets = _job_inputs(args, need_meta=True)

    shots_by_idx = {s.index: s for s in shots}
    pending: list[tuple[int, list[Path], str]] = []
    for s_idx, tgts in sorted(job.body_targets_by_shot(shots, targets).items()):
        shot_sig = job.clean_bg_sig_for(s_idx, tgts, args.inpaint_stride)
        if not args.force and job.clean_bg_matches(s_idx, shot_sig):
            continue
        pending.append((s_idx, [job.mask_path(s_idx, t.target_id) for t in tgts], shot_sig))

    if not pending:
        return 0

    if args.no_download:
        lama_model = get_models_dir(args.models_dir) / MODEL_SPECS["lama"].filename
        if not lama_model.is_file():
            raise FileNotFoundError(f"Falta el modelo LaMa ONNX: {lama_model}")
    else:
        lama_model = ensure_models(keys=["lama"], models_dir=args.models_dir)["lama"]

    prog = _Progress(sum(shots_by_idx[i].frame_count for i, _, _ in pending), on_progress, args.progress)
    prog.start()
    with HybridVideoInpainter(lama_model, prefer_gpu=not args.cpu_only) as inpainter:
        for s_idx, m_paths, shot_sig in pending:
            shot = shots_by_idx[s_idx]
            weight = float(shot.frame_count)
            dst = job.clean_bg_path(s_idx)
            # Firma fuera mientras se escribe: un corte a medias nunca deja un MP4 "válido".
            job.clean_bg_meta_path(s_idx).unlink(missing_ok=True)
            tmp = dst.with_name(dst.stem + ".partial.mp4")
            tmp.unlink(missing_ok=True)
            produced = inpainter.inpaint_shot(
                args.video,
                shot,
                m_paths,
                tmp,
                fps=meta.fps,
                stride=args.inpaint_stride,
                on_progress=lambda d, t, w=weight: prog.part(w, d / max(1, t)),
            )
            if produced == tmp and tmp.is_file():
                os.replace(tmp, dst)
                job.save_clean_bg_sig(s_idx, shot_sig)
            else:
                # Máscaras vacías: no hay nada que borrar; se recuerda para no reintentarlo.
                tmp.unlink(missing_ok=True)
                dst.unlink(missing_ok=True)
                job.save_clean_bg_sig(s_idx, shot_sig, empty=True)
            prog.advance(weight)
    prog.finish()
    return 0


def _run_pose_stage(args: argparse.Namespace, on_progress: ProgressFn | None) -> int:
    job, meta, shots, targets = _job_inputs(args, need_meta=True)

    shots_by_idx = {s.index: s for s in shots}
    lipsync = bool(args.audio_lipsync and meta.has_audio)
    pending: list[tuple[TargetSpec, str]] = []
    for tgt in targets:
        shot = shots_by_idx.get(tgt.shot_index)
        if shot is None:
            continue
        sig = job.track_sig_for(tgt, shot, audio_lipsync=lipsync)
        if not args.force and job.track_matches(tgt.shot_index, tgt.target_id, sig):
            continue
        pending.append((tgt, sig))

    if not pending:
        return 0

    if args.no_download:
        m_dir = get_models_dir(args.models_dir)
        pose_model = m_dir / MODEL_SPECS["pose_art"].filename
        depth_model = m_dir / MODEL_SPECS["depth_small"].filename
        hand_model = m_dir / MODEL_SPECS["hand"].filename
        if not pose_model.is_file():
            raise FileNotFoundError(f"Falta el modelo RTMPose: {pose_model}")
    else:
        resolved = ensure_models(keys=["pose_art", "depth_small", "hand"], models_dir=args.models_dir)
        pose_model = resolved["pose_art"]
        depth_model = resolved["depth_small"]
        hand_model = resolved["hand"]

    total_frames = max((s.end_frame for s in shots), default=meta.frame_count)
    audio_mouth = (
        extract_audio_mouth_envelope(args.video, meta.fps, total_frames) if lipsync else None
    )

    from curituber.video.depth import DepthV2Session
    from curituber.video.pose_track import RtmPoseSession

    prefer_gpu = not args.cpu_only
    prog = _Progress(
        sum(shots_by_idx[t.shot_index].frame_count for t, _ in pending), on_progress, args.progress
    )
    prog.start()
    # Sesiones compartidas por todos los personajes y planos (no guardan estado entre llamadas).
    # Los detectores de manos sí siguen la mano de frame a frame, así que esos van por personaje.
    pose_session = RtmPoseSession(pose_model, prefer_gpu=prefer_gpu)
    depth_session = DepthV2Session(depth_model, prefer_gpu=prefer_gpu) if depth_model.is_file() else None
    try:
        for tgt, sig in pending:
            shot = shots_by_idx[tgt.shot_index]
            weight = float(shot.frame_count)
            mask_file = job.mask_path(tgt.shot_index, tgt.target_id) if tgt.prompts else None
            track = extract_shot_pose_track(
                args.video,
                shot,
                tgt,
                pose_model,
                mask_npz=mask_file if (mask_file is not None and mask_file.is_file()) else None,
                audio_mouth=audio_mouth,
                prefer_gpu=prefer_gpu,
                session=pose_session,
            )
            prog.part(weight, 0.55)
            if depth_session is not None:
                track = enrich_track_with_depth(
                    args.video,
                    shot,
                    track,
                    depth_model,
                    stride=3,
                    prefer_gpu=prefer_gpu,
                    session=depth_session,
                )
            prog.part(weight, 0.8)
            if hand_model.is_file():
                track = enrich_track_with_hands(
                    args.video, shot, track, hand_model, fps=meta.fps, stride=1
                )
            job.save_track(track, sig)
            prog.advance(weight)
    finally:
        if depth_session is not None:
            depth_session.close()
        del pose_session
    prog.finish()
    return 0


def _run_occlusion_stage(args: argparse.Namespace, on_progress: ProgressFn | None) -> int:
    from curituber.video.depth import DepthV2Session
    from curituber.video.occlusion import compute_shot_occlusions

    job, _, shots, targets = _job_inputs(args, need_meta=False)

    shots_by_idx = {s.index: s for s in shots}
    pending: list[tuple[int, list[TargetSpec], str]] = []
    for s_idx, tgts in sorted(job.masked_targets_by_shot(shots, targets).items()):
        shot_sig = job.occlusion_sig_for(s_idx, tgts, args.occlusion_stride)
        if not args.force and all(job.occlusion_matches(s_idx, t.target_id, shot_sig) for t in tgts):
            continue
        pending.append((s_idx, tgts, shot_sig))

    if not pending:
        return 0

    if args.no_download:
        depth_model = get_models_dir(args.models_dir) / MODEL_SPECS["depth_small"].filename
        if not depth_model.is_file():
            raise FileNotFoundError(f"Falta el modelo Depth V2 ONNX: {depth_model}")
    else:
        depth_model = ensure_models(keys=["depth_small"], models_dir=args.models_dir)["depth_small"]

    prog = _Progress(sum(shots_by_idx[i].frame_count for i, _, _ in pending), on_progress, args.progress)
    prog.start()
    session = DepthV2Session(depth_model, prefer_gpu=not args.cpu_only)
    try:
        for s_idx, tgts, shot_sig in pending:
            shot = shots_by_idx[s_idx]
            weight = float(shot.frame_count)
            mask_paths = {t.target_id: job.mask_path(s_idx, t.target_id) for t in tgts}
            tracks_by_id = {}
            for t in tgts:
                tr = job.load_track(s_idx, t.target_id)
                if tr is not None:
                    tracks_by_id[t.target_id] = tr
            compute_shot_occlusions(
                args.video,
                shot,
                tgts,
                mask_paths,
                tracks_by_id,
                depth_model,
                job.depth_dir,
                shot_sig=shot_sig,
                stride=args.occlusion_stride,
                prefer_gpu=not args.cpu_only,
                on_progress=lambda d, t, w=weight: prog.part(w, d / max(1, t)),
                session=session,
            )
            prog.advance(weight)
    finally:
        session.close()
    prog.finish()
    return 0


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--job-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--progress", action="store_true", help="Escribe líneas @@progress en stdout.")


def main(argv: list[str] | None = None, *, on_progress: ProgressFn | None = None) -> int:
    parser = argparse.ArgumentParser(description="Worker interno para fases de Curituber Video.")
    sub = parser.add_subparsers(dest="stage", required=True)

    p_pose = sub.add_parser("pose", help="Extrae poses 2D suavizadas con RTMPose Human-Art.")
    _add_common(p_pose)
    p_pose.add_argument("--audio-lipsync", action="store_true")

    p_seg = sub.add_parser("segment", help="Genera máscaras multi-personaje con SAM 2.1 Tiny.")
    _add_common(p_seg)
    p_seg.add_argument("--mask-stride", type=int, default=0)

    p_inp = sub.add_parser("inpaint", help="Borra personajes del fondo con mediana temporal + LaMa ONNX.")
    _add_common(p_inp)
    p_inp.add_argument("--inpaint-stride", type=int, default=0)

    p_occ = sub.add_parser("occlusion", help="Calcula oclusiones de primer plano con Depth Anything V2.")
    _add_common(p_occ)
    p_occ.add_argument("--occlusion-stride", type=int, default=0)

    args = parser.parse_args(argv)
    stages = {
        "pose": _run_pose_stage,
        "segment": _run_segment_stage,
        "inpaint": _run_inpaint_stage,
        "occlusion": _run_occlusion_stage,
    }
    stage_fn = stages.get(args.stage)
    if stage_fn is None:
        return 1
    return stage_fn(args, on_progress)


if __name__ == "__main__":
    raise SystemExit(main())
