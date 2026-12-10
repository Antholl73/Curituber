"""Interfaz de línea de comandos para Curituber."""

from __future__ import annotations

import argparse
from pathlib import Path

from curituber.app.avatar_runner import run_avatar_loop
from curituber.app.track_runner import run_tracking_loop
from curituber.assets.models import MODEL_SPECS, ensure_models


def _add_capture_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="0", help="Índice o ruta de cámara (ej. 0 o /dev/video0).")
    parser.add_argument("--width", type=int, default=640, help="Ancho de captura.")
    parser.add_argument("--height", type=int, default=480, help="Alto de captura.")
    parser.add_argument("--fps", type=int, default=30, help="FPS solicitados a la cámara.")
    parser.add_argument("--fourcc", default="MJPG", help="Formato FOURCC (MJPG o YUYV).")
    parser.add_argument(
        "--pose-model",
        choices=["lite", "full"],
        default="full",
        help="Variante de PoseLandmarker (full recomendado para cruces/baile, o lite).",
    )
    parser.add_argument(
        "--hands",
        choices=["auto", "always", "off"],
        default="auto",
        help="Tracking de manos (auto=activo en solo torso o muñecas en cuadro).",
    )
    parser.add_argument("--no-face", action="store_true", help="Desactiva FaceLandmarker.")
    parser.add_argument("--no-mic", action="store_true", help="Desactiva lip-sync por micrófono.")
    parser.add_argument("--mic-device", default=None, help="Índice o nombre del micrófono.")
    parser.add_argument(
        "--mic-gain",
        type=float,
        default=1.0,
        help="Sensibilidad del micrófono para lip-sync (por defecto 1.0).",
    )
    parser.add_argument("--no-mirror", action="store_true", help="No invertir horizontalmente la cámara.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Ejecuta sin ventana gráfica (ideal para medir FPS/RAM).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Detener automáticamente tras N frames (0 = infinito).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="curituber",
        description="Curituber: character swap 3D ligero en tiempo real.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download-models", help="Descarga modelos ligeros locales.")
    dl.add_argument(
        "--group",
        choices=["all", "tracking", "oneshot"],
        default="all",
        help="Grupo de modelos a descargar.",
    )
    dl.add_argument("--force", action="store_true", help="Re-descargar aunque ya existan.")

    tr = sub.add_parser("track", help="Hito 1: captura + tracker 3D + vista de diagnóstico.")
    _add_capture_args(tr)

    av = sub.add_parser("avatar", help="Hito 2: renderiza avatar 3D (.glb) animado en vivo.")
    _add_capture_args(av)
    av.add_argument("--glb", type=Path, default=None, help="Ruta a modelo .glb (opcional).")
    av.add_argument(
        "--bg",
        choices=["transparent", "green", "dark"],
        default="transparent",
        help="Fondo del modo avatar (transparent, green o dark).",
    )
    av.add_argument(
        "--framing",
        choices=["auto", "full", "upper"],
        default="auto",
        help="Encuadre de cámara virtual (auto según modo sentado/cuerpo completo).",
    )
    av.add_argument("--show-cam", action="store_true", help="Mostrar cámara PIP en la esquina.")
    av.add_argument("--win-width", type=int, default=960, help="Ancho de ventana 3D.")
    av.add_argument("--win-height", type=int, default=720, help="Alto de ventana 3D.")
    return parser


def _parse_devices(args: argparse.Namespace) -> tuple[int | str, int | str | None]:
    device: int | str = int(args.device) if args.device.isdigit() else args.device
    mic_dev: int | str | None = (
        int(args.mic_device)
        if args.mic_device is not None and args.mic_device.isdigit()
        else args.mic_device
    )
    return device, mic_dev


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "download-models":
        keys = (
            None
            if args.group == "all"
            else [k for k, spec in MODEL_SPECS.items() if spec.group == args.group]
        )
        ensure_models(keys=keys, force=args.force)
        return 0

    if args.command == "track":
        device, mic_dev = _parse_devices(args)
        stats = run_tracking_loop(
            device=device,
            width=args.width,
            height=args.height,
            fps=args.fps,
            fourcc=args.fourcc,
            pose_variant=args.pose_model,
            enable_face=not args.no_face,
            hands_mode=args.hands,
            enable_mic=not args.no_mic,
            mic_device=mic_dev,
            mic_gain=args.mic_gain,
            headless=args.headless,
            max_frames=args.frames,
            mirror=not args.no_mirror,
        )
        print(
            f"[Hito 1 Resumen] frames={stats.frames} | avg_fps={stats.avg_fps:.1f} | "
            f"avg_track={stats.avg_track_ms:.1f}ms | peak_rss={stats.peak_rss_mb:.1f}MB"
        )
        return 0

    if args.command == "avatar":
        device, mic_dev = _parse_devices(args)
        stats = run_avatar_loop(
            glb_path=args.glb,
            device=device,
            width=args.width,
            height=args.height,
            fps=args.fps,
            fourcc=args.fourcc,
            pose_variant=args.pose_model,
            enable_face=not args.no_face,
            hands_mode=args.hands,
            enable_mic=not args.no_mic,
            mic_device=mic_dev,
            mic_gain=args.mic_gain,
            bg_mode=args.bg,
            show_cam=args.show_cam,
            camera_framing=args.framing,
            win_width=args.win_width,
            win_height=args.win_height,
            headless=args.headless,
            max_frames=args.frames,
            mirror=not args.no_mirror,
        )
        print(
            f"[Hito 2 Resumen] frames={stats.frames} | avg_fps={stats.avg_fps:.1f} | "
            f"avg_pipe={stats.avg_track_ms:.1f}ms | peak_rss={stats.peak_rss_mb:.1f}MB"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
