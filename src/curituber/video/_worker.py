"""Subproceso efímero para fases neurales de video (garantiza liberar el 100 % de VRAM)."""

from __future__ import annotations

import argparse
from pathlib import Path

from curituber.assets.models import MODEL_SPECS, SAM21_MODEL_KEYS, ensure_models, get_models_dir
from curituber.video.depth import enrich_track_with_depth
from curituber.video.hand_track import enrich_track_with_hands
from curituber.video.io import extract_audio_mouth_envelope
from curituber.video.job import VideoJob
from curituber.video.pose_track import extract_shot_pose_track


def _run_segment_stage(args: argparse.Namespace) -> int:
    from curituber.video.segmentation import Sam21VideoSegmenter, prompts_signature

    job = VideoJob(args.job_dir)
    shots = job.load_shots()
    targets = job.load_targets()
    if shots is None or targets is None:
        raise RuntimeError(f"Trabajo de video incompleto en {args.job_dir}")

    if not args.no_download:
        ensure_models(keys=list(SAM21_MODEL_KEYS), models_dir=args.models_dir)

    shots_by_idx = {s.index: s for s in shots}
    pending_by_shot: dict[int, list] = {}
    for tgt in targets:
        if not tgt.prompts:
            continue
        shot = shots_by_idx.get(tgt.shot_index)
        if shot is None:
            continue
        sig = prompts_signature(tgt, shot)
        if not args.force and job.mask_matches(tgt.shot_index, tgt.target_id, sig):
            continue
        pending_by_shot.setdefault(tgt.shot_index, []).append(tgt)

    if not pending_by_shot:
        return 0

    with Sam21VideoSegmenter(args.models_dir, prefer_gpu=not args.cpu_only) as seg:
        for s_idx in sorted(pending_by_shot):
            shot = shots_by_idx[s_idx]
            tgts = pending_by_shot[s_idx]
            seg.track_shot(
                args.video,
                shot,
                tgts,
                job.masks_dir,
                stride=args.mask_stride,
            )
            # Invalidar tracks antiguos de estos objetivos para que RTMPose use las nuevas máscaras.
            for tgt in tgts:
                old_track = job.track_path(tgt.shot_index, tgt.target_id)
                old_track.unlink(missing_ok=True)
    return 0


def _run_inpaint_stage(args: argparse.Namespace) -> int:
    import hashlib
    import json

    from curituber.video.inpaint import HybridVideoInpainter
    from curituber.video.segmentation import prompts_signature

    job = VideoJob(args.job_dir)
    meta = job.load_meta()
    shots = job.load_shots()
    targets = job.load_targets()
    if meta is None or shots is None or targets is None:
        raise RuntimeError(f"Trabajo de video incompleto en {args.job_dir}")

    if args.no_download:
        lama_model = get_models_dir(args.models_dir) / MODEL_SPECS["lama"].filename
        if not lama_model.is_file():
            raise FileNotFoundError(f"Falta el modelo LaMa ONNX: {lama_model}")
    else:
        lama_model = ensure_models(keys=["lama"], models_dir=args.models_dir)["lama"]

    shots_by_idx = {s.index: s for s in shots}
    body_by_shot: dict[int, list] = {}
    for tgt in targets:
        # En modo `head` no se borra el cuerpo ni la cabeza original: solo se sobrepone.
        if tgt.mode != "body" or not tgt.prompts:
            continue
        if tgt.shot_index in shots_by_idx and job.mask_path(tgt.shot_index, tgt.target_id).is_file():
            body_by_shot.setdefault(tgt.shot_index, []).append(tgt)

    pending: list[tuple[int, list[Path], str]] = []
    for s_idx in sorted(body_by_shot):
        shot = shots_by_idx[s_idx]
        tgts = sorted(body_by_shot[s_idx], key=lambda t: t.target_id)
        sigs = [prompts_signature(t, shot) for t in tgts]
        shot_sig = hashlib.sha1(json.dumps(sigs).encode("utf-8")).hexdigest()[:16]
        if not args.force and job.clean_bg_matches(s_idx, shot_sig):
            continue
        m_paths = [job.mask_path(s_idx, t.target_id) for t in tgts]
        pending.append((s_idx, m_paths, shot_sig))

    if not pending:
        return 0

    with HybridVideoInpainter(lama_model, prefer_gpu=not args.cpu_only) as inpainter:
        for s_idx, m_paths, shot_sig in pending:
            shot = shots_by_idx[s_idx]
            dst = job.clean_bg_path(s_idx)
            inpainter.inpaint_shot(
                args.video,
                shot,
                m_paths,
                dst,
                fps=meta.fps,
                stride=args.inpaint_stride,
            )
            if dst.is_file():
                job.save_clean_bg_sig(s_idx, shot_sig)
    return 0


def _run_pose_stage(args: argparse.Namespace) -> int:
    job = VideoJob(args.job_dir)
    meta = job.load_meta()
    shots = job.load_shots()
    targets = job.load_targets()
    if meta is None or shots is None or targets is None:
        raise RuntimeError(f"Trabajo de video incompleto en {args.job_dir}")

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
        extract_audio_mouth_envelope(args.video, meta.fps, total_frames)
        if args.audio_lipsync and meta.has_audio
        else None
    )

    shots_by_idx = {s.index: s for s in shots}
    for tgt in targets:
        if not args.force and job.track_path(tgt.shot_index, tgt.target_id).is_file():
            continue
        shot = shots_by_idx.get(tgt.shot_index)
        if shot is None:
            continue
        mask_file = job.mask_path(tgt.shot_index, tgt.target_id) if tgt.prompts else None
        track = extract_shot_pose_track(
            args.video,
            shot,
            tgt,
            pose_model,
            mask_npz=mask_file if (mask_file is not None and mask_file.is_file()) else None,
            audio_mouth=audio_mouth,
            prefer_gpu=not args.cpu_only,
        )
        if depth_model.is_file():
            track = enrich_track_with_depth(
                args.video,
                shot,
                track,
                depth_model,
                stride=3,
                prefer_gpu=not args.cpu_only,
            )
        if hand_model.is_file():
            track = enrich_track_with_hands(
                args.video, shot, track, hand_model, fps=meta.fps, stride=1
            )
        job.save_track(track)
    return 0


def _run_occlusion_stage(args: argparse.Namespace) -> int:
    import hashlib
    import json

    from curituber.video.occlusion import compute_shot_occlusions
    from curituber.video.segmentation import prompts_signature

    job = VideoJob(args.job_dir)
    shots = job.load_shots()
    targets = job.load_targets()
    if shots is None or targets is None:
        raise RuntimeError(f"Trabajo de video incompleto en {args.job_dir}")

    if args.no_download:
        depth_model = get_models_dir(args.models_dir) / MODEL_SPECS["depth_small"].filename
        if not depth_model.is_file():
            raise FileNotFoundError(f"Falta el modelo Depth V2 ONNX: {depth_model}")
    else:
        depth_model = ensure_models(keys=["depth_small"], models_dir=args.models_dir)["depth_small"]

    shots_by_idx = {s.index: s for s in shots}
    masked_by_shot: dict[int, list] = {}
    for tgt in targets:
        if not tgt.prompts or tgt.shot_index not in shots_by_idx:
            continue
        if job.mask_path(tgt.shot_index, tgt.target_id).is_file():
            masked_by_shot.setdefault(tgt.shot_index, []).append(tgt)

    for s_idx in sorted(masked_by_shot):
        shot = shots_by_idx[s_idx]
        tgts = sorted(masked_by_shot[s_idx], key=lambda t: t.target_id)
        sig_payload = [[t.target_id, t.mode, prompts_signature(t, shot)] for t in tgts]
        shot_sig = hashlib.sha1(json.dumps(sig_payload).encode("utf-8")).hexdigest()[:16]
        if not args.force and all(job.occlusion_matches(s_idx, t.target_id, shot_sig) for t in tgts):
            continue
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
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Worker interno para fases de Curituber Video.")
    sub = parser.add_subparsers(dest="stage", required=True)

    p_pose = sub.add_parser("pose", help="Extrae poses 2D suavizadas con RTMPose Human-Art.")
    p_pose.add_argument("--video", type=Path, required=True)
    p_pose.add_argument("--job-dir", type=Path, required=True)
    p_pose.add_argument("--models-dir", type=Path, default=None)
    p_pose.add_argument("--cpu-only", action="store_true")
    p_pose.add_argument("--no-download", action="store_true")
    p_pose.add_argument("--audio-lipsync", action="store_true")
    p_pose.add_argument("--force", action="store_true")

    p_seg = sub.add_parser("segment", help="Genera máscaras multi-personaje con SAM 2.1 Tiny.")
    p_seg.add_argument("--video", type=Path, required=True)
    p_seg.add_argument("--job-dir", type=Path, required=True)
    p_seg.add_argument("--models-dir", type=Path, default=None)
    p_seg.add_argument("--mask-stride", type=int, default=0)
    p_seg.add_argument("--cpu-only", action="store_true")
    p_seg.add_argument("--no-download", action="store_true")
    p_seg.add_argument("--force", action="store_true")

    p_inp = sub.add_parser("inpaint", help="Borra personajes del fondo con mediana temporal + LaMa ONNX.")
    p_inp.add_argument("--video", type=Path, required=True)
    p_inp.add_argument("--job-dir", type=Path, required=True)
    p_inp.add_argument("--models-dir", type=Path, default=None)
    p_inp.add_argument("--inpaint-stride", type=int, default=0)
    p_inp.add_argument("--cpu-only", action="store_true")
    p_inp.add_argument("--no-download", action="store_true")
    p_inp.add_argument("--force", action="store_true")

    p_occ = sub.add_parser("occlusion", help="Calcula oclusiones de primer plano con Depth Anything V2.")
    p_occ.add_argument("--video", type=Path, required=True)
    p_occ.add_argument("--job-dir", type=Path, required=True)
    p_occ.add_argument("--models-dir", type=Path, default=None)
    p_occ.add_argument("--occlusion-stride", type=int, default=0)
    p_occ.add_argument("--cpu-only", action="store_true")
    p_occ.add_argument("--no-download", action="store_true")
    p_occ.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.stage == "pose":
        return _run_pose_stage(args)
    if args.stage == "segment":
        return _run_segment_stage(args)
    if args.stage == "inpaint":
        return _run_inpaint_stage(args)
    if args.stage == "occlusion":
        return _run_occlusion_stage(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
