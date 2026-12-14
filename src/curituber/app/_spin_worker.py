"""Subproceso que renderiza la vuelta de un avatar y la guarda como tira PNG para el menú."""

from __future__ import annotations

import argparse
from pathlib import Path

from curituber.app.spin_cache import SPIN_FRAMES, SPIN_HEIGHT, save_strip
from curituber.render.turntable import render_turntable


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("glb", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", type=int, default=SPIN_FRAMES)
    p.add_argument("--height", type=int, default=SPIN_HEIGHT)
    args = p.parse_args(argv)
    save_strip(render_turntable(args.glb, frames=args.frames, height=args.height), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
