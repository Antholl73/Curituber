"""Subproceso efímero para construir el avatar One-Shot y liberar 100% de ONNX/VRAM."""

from __future__ import annotations

import argparse
from pathlib import Path

from curituber.avatar.pipeline import IMPORT_STAGES, build_or_load_avatar, propose_points
from curituber.avatar.pose_points import save_points
from curituber.core.tasks import ProgressEvent, emit_progress


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--force-matting", action="store_true")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--grid-height", type=int, default=160)
    p.add_argument("--tex-size", type=int, default=896)
    p.add_argument("--points-only", action="store_true")
    p.add_argument("--progress", action="store_true", help="Avisa de cada fase por stdout")
    args = p.parse_args(argv)

    if args.points_only:
        points = propose_points(
            args.image,
            cache_dir=args.cache_dir,
            models_dir=args.models_dir,
            isolate_process=False,
        )
        save_points(args.out, points)
        return 0

    build_or_load_avatar(
        args.image,
        output_path=args.out,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        auto_download=not args.no_download,
        force=args.force,
        force_matting=args.force_matting,
        prefer_gpu=not args.cpu_only,
        grid_height=args.grid_height,
        max_tex_dim=args.tex_size,
        isolate_process=False,
        on_progress=_report_stage if args.progress else None,
    )
    return 0


def _report_stage(ev: ProgressEvent) -> None:
    emit_progress(ev.phase_index - 1, len(IMPORT_STAGES))


if __name__ == "__main__":
    raise SystemExit(main())
