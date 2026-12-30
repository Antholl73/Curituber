"""Interfaz de línea de comandos para Curituber."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

from curituber.app.malloc_arenas import limit_malloc_arenas

# Antes de importar NumPy, OpenCV o MediaPipe, que crean hilos (ver `malloc_arenas`).
limit_malloc_arenas()

from curituber.assets.models import MODEL_SPECS, ensure_models
from curituber.avatar import build_or_load_avatar, propose_points, store_points


def _add_capture_args(parser: argparse.ArgumentParser) -> None:
    """Opciones comunes de cámara, tracking y micrófono (`track` y `avatar`)."""
    parser.add_argument(
        "--device",
        default="auto",
        help="Índice o ruta de cámara (por defecto auto; ej. 0, 1 o /dev/video1).",
    )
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
    parser.add_argument(
        "--no-mirror", action="store_true", help="No invertir horizontalmente la cámara."
    )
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
    """Define todos los subcomandos de `curituber` y sus opciones."""
    parser = argparse.ArgumentParser(
        prog="curituber",
        description="Curituber: character swap 3D ligero en tiempo real.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Si algo falla, muestra el error original completo (además de la explicación).",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    sub.add_parser(
        "menu",
        help="Menú interactivo ligero en terminal para importar, gestionar y lanzar avatares.",
    )

    dl = sub.add_parser("download-models", help="Descarga modelos ligeros locales.")
    dl.add_argument(
        "--group",
        choices=["all", "tracking", "oneshot", "video"],
        default="all",
        help="Grupo de modelos a descargar.",
    )
    dl.add_argument("--force", action="store_true", help="Re-descargar aunque ya existan.")

    imp = sub.add_parser(
        "import-avatar",
        help="Hito 3: convierte 1 imagen a avatar 3D (.glb) cacheado con IS-Net + Depth V2.",
    )
    imp.add_argument(
        "image",
        type=Path,
        help="Imagen del personaje, o una hoja con su frente, espalda y perfiles.",
    )
    imp.add_argument("--out", type=Path, default=None, help="Ruta destino del .glb (opcional).")
    imp.add_argument("--force", action="store_true", help="Reconstruir ignorando caché.")
    imp.add_argument(
        "--force-matting",
        action="store_true",
        help="Forzar segmentación IS-Net incluso si la imagen trae canal alfa.",
    )
    imp.add_argument(
        "--edit-points",
        action="store_true",
        help="Abre un editor para corregir a mano hombros, codos, rodillas, etc.",
    )
    imp.add_argument("--cpu-only", action="store_true", help="Ejecutar ONNX estrictamente en CPU.")
    imp.add_argument("--grid-height", type=int, default=160, help="Resolución de malla vertical.")
    imp.add_argument("--tex-size", type=int, default=896, help="Tamaño máximo de textura frontal.")

    tr = sub.add_parser("track", help="Hito 1: captura + tracker 3D + vista de diagnóstico.")
    _add_capture_args(tr)

    av = sub.add_parser(
        "avatar", help="Hito 2/3: renderiza avatar 3D (.glb o imagen) animado en vivo."
    )
    _add_capture_args(av)
    av.add_argument("--glb", type=Path, default=None, help="Ruta a modelo .glb (opcional).")
    av.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Imagen de referencia para generar/cargar el avatar 3D one-shot.",
    )
    av.add_argument(
        "--rebuild-avatar",
        action="store_true",
        help="Regenera el avatar desde --image ignorando el caché.",
    )
    av.add_argument(
        "--bg",
        choices=["transparent", "green", "dark"],
        default="transparent",
        help="Fondo del modo avatar (transparent, green o dark).",
    )
    av.add_argument(
        "--framing",
        choices=["auto", "stream", "upper", "full"],
        default="auto",
        help=(
            "Encuadre de cámara: auto, stream (abdomen para arriba), upper (muslos) o full "
            "(cuerpo entero)."
        ),
    )
    av.add_argument("--show-cam", action="store_true", help="Mostrar cámara PIP en la esquina.")
    av.add_argument("--win-width", type=int, default=960, help="Ancho de ventana 3D.")
    av.add_argument("--win-height", type=int, default=720, help="Alto de ventana 3D.")
    av.add_argument(
        "--borderless",
        action="store_true",
        help="Ventana sin bordes (útil para captura con transparencia en OBS/Niri).",
    )
    av.add_argument(
        "--virtual-cam",
        action="store_true",
        help="Enviar el avatar 3D a una cámara virtual v4l2loopback (Discord/OBS/Meet).",
    )
    av.add_argument(
        "--vcam-device",
        type=str,
        default=None,
        help="Dispositivo v4l2loopback explícito (ej. /dev/video10). Por defecto se autodetecta.",
    )
    av.add_argument(
        "--vcam-size",
        type=str,
        default="960x720",
        help="Resolución de salida de la cámara virtual ANCHOxALTO (ej. 1280x720).",
    )
    av.add_argument(
        "--vcam-bg",
        choices=["green", "dark", "blue"],
        default="green",
        help="Fondo de la cámara virtual (green para chroma en OBS/Discord, dark o blue).",
    )
    av.add_argument(
        "--profile",
        action="store_true",
        help="Imprimir informe detallado de RAM RSS, FPS y latencia al terminar.",
    )

    ss = sub.add_parser(
        "stream-setup",
        help="Muestra el estado de cámara virtual y guía de OBS para Linux, Windows o macOS.",
    )
    ss.add_argument(
        "--os",
        dest="target_os",
        choices=["auto", "linux", "windows", "macos"],
        default="auto",
        help="Sistema operativo a mostrar (por defecto detecta el actual).",
    )

    sw = sub.add_parser(
        "switch",
        help=(
            "Cambia el avatar de una sesión en vivo sin reiniciar la cámara (p. ej. 1, 0, next, "
            "nombre)."
        ),
    )
    sw.add_argument(
        "target",
        help="Slot [1-9], 0/mannequin, next/prev, nombre parcial en caché o ruta a .glb.",
    )

    sv = sub.add_parser(
        "swap-video",
        help="Hito 6: reemplaza personajes en un video corto y exporta un MP4 con audio.",
    )
    sv.add_argument("video", type=Path, help="Ruta del video de entrada (.mp4, .mkv, .webm).")
    sv.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="Ruta del MP4 de salida (por defecto <video>_curi.mp4).",
    )
    sv.add_argument("--glb", type=Path, default=None, help="Ruta a avatar .glb cacheado.")
    sv.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Imagen de referencia para construir/cargar el avatar 3D.",
    )
    sv.add_argument(
        "--mode",
        choices=["body", "head"],
        default="body",
        help="Modo de reemplazo: body (cuerpo completo) o head (solo cabeza).",
    )
    sv.add_argument(
        "--no-scenes",
        action="store_true",
        help="Desactivar detección automática de cortes de plano.",
    )
    sv.add_argument(
        "--scene-threshold",
        type=float,
        default=0.42,
        help="Umbral de detección de cortes de plano (por defecto 0.42).",
    )
    sv.add_argument(
        "--audio-lipsync",
        action="store_true",
        help="Activar apertura de boca por volumen del audio (desactivado por defecto para no mover la boca con música).",
    )
    sv.add_argument(
        "--preview",
        type=float,
        default=0.0,
        metavar="SEGUNDOS",
        help="Vista previa rápida: procesa solo los primeros SEGUNDOS del clip (caché aparte).",
    )
    sv.add_argument(
        "--tint",
        type=float,
        default=0.25,
        help="Intensidad [0..1] del tinte ambiental sobre el avatar (por defecto 0.25).",
    )
    sv.add_argument(
        "--scale-margin",
        type=float,
        default=1.12,
        help="Factor de cobertura de tamaño sobre el personaje original (por defecto 1.12).",
    )
    sv.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Procesar solo los primeros N frames (0 = clip completo).",
    )
    sv.add_argument(
        "--force-retrack",
        action="store_true",
        help="Recalcular máscaras y poses ignorando el caché del trabajo.",
    )
    sv.add_argument(
        "--select",
        action="store_true",
        help="Abrir selector interactivo para elegir personaje(s) por plano con clic y vista previa SAM 2.1.",
    )
    sv.add_argument(
        "--target",
        dest="targets",
        action="append",
        default=[],
        help=(
            "Seleccionar personaje por CLI: SHOT:X,Y[;[-]X2,Y2][@FRAME][:body|head[:ruta.glb]] "
            "(repetible para varios personajes)."
        ),
    )
    sv.add_argument(
        "--mask-stride",
        type=int,
        default=0,
        help="Paso de frames para SAM 2.1 (0=auto: 1 en GPU, 6 en CPU con flujo óptico).",
    )
    sv.add_argument(
        "--no-inpaint",
        action="store_true",
        help="Desactivar borrado del personaje original en el fondo (vista rápida).",
    )
    sv.add_argument(
        "--inpaint-stride",
        type=int,
        default=0,
        help="Paso de frames para LaMa en cámara móvil (0=auto: 3 en GPU, 6 en CPU; fija=mediana).",
    )
    sv.add_argument(
        "--no-occlusion",
        action="store_true",
        help="Desactivar oclusiones de primer plano con Depth Anything V2.",
    )
    sv.add_argument(
        "--occlusion-stride",
        type=int,
        default=0,
        help="Paso de frames para oclusiones Depth V2 (0=auto: 2 en GPU, 4 en CPU).",
    )
    sv.add_argument(
        "--cpu-only",
        action="store_true",
        help="Ejecutar los modelos ONNX de video estrictamente en CPU.",
    )
    return parser


def _parse_size(raw: str) -> tuple[int, int]:
    """`'960x720'` -> `(960, 720)` (mínimo 64 px por lado)."""
    parts = raw.lower().split("x", 1)
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Resolución inválida '{raw}': usa formato ANCHOxALTO (ej. 960x720).")
    return max(64, int(parts[0])), max(64, int(parts[1]))


def _edit_points(image: Path) -> bool:
    """Corrige a mano los puntos del cuerpo; False si la persona cancela."""
    from curituber.app.points_editor import edit_points
    from curituber.avatar.image_source import load_reference_rgba

    edited = edit_points(load_reference_rgba(image), propose_points(image))
    if edited is None:
        return False
    store_points(image, edited)
    return True


def _parse_devices(args: argparse.Namespace) -> tuple[int | str, int | str | None]:
    """Cámara y micrófono como índice entero si son números; si no, ruta o nombre."""
    device: int | str = int(args.device) if args.device.isdigit() else args.device
    mic_dev: int | str | None = (
        int(args.mic_device)
        if args.mic_device is not None and args.mic_device.isdigit()
        else args.mic_device
    )
    return device, mic_dev


# Título del aviso de error según el subcomando.
_ERROR_TITLES = {
    "download-models": "No se pudieron descargar los modelos",
    "import-avatar": "No se pudo importar el personaje",
    "track": "No se pudo iniciar el seguimiento",
    "avatar": "No se pudo iniciar el avatar en vivo",
    "switch": "No se pudo cambiar de avatar",
    "stream-setup": "No se pudo preparar la guía de streaming",
    "swap-video": "No se pudo procesar el video",
}


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada de `curituber`; sin subcomando abre el menú interactivo.

    Los errores se explican en palabras claras; `--debug` añade el error original, que además
    queda guardado en `cache/logs/ultimo_error.txt`.
    """
    args = _build_parser().parse_args(argv)
    try:
        return _run_command(args)
    except KeyboardInterrupt:
        print("\nCancelado.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - se explica y se guarda en vez de un traceback
        from curituber.app.friendly_errors import explain, print_cli_error, save_details

        title = _ERROR_TITLES.get(args.command or "menu", "Curituber se detuvo por un error")
        report = explain(exc, title=title, action=f"curituber {args.command or 'menu'}")
        print_cli_error(report, save_details(report), debug=args.debug)
        return 1


def _run_command(args: argparse.Namespace) -> int:
    """Ejecuta el subcomando ya interpretado."""
    if args.command in (None, "menu"):
        from curituber.app.menu import run_menu

        return run_menu()

    if args.command == "download-models":
        keys = (
            None
            if args.group == "all"
            else [k for k, spec in MODEL_SPECS.items() if spec.group == args.group]
        )
        ensure_models(keys=keys, force=args.force)
        return 0

    if args.command == "import-avatar":
        from curituber.app.progress_ui import StageProgressPrinter
        from curituber.core.tasks import TaskCancelled

        if args.edit_points and not _edit_points(args.image):
            print("[Importar] Edición cancelada: no se cambió nada.")
            return 1
        # Misma barra por fases que `swap-video` (en logs, una línea por fase).
        printer = StageProgressPrinter(
            lambda line: print(line, flush=True),
            inline=sys.stdout.isatty(),
            width=shutil.get_terminal_size((100, 24)).columns - 1,
            indent="[Importar] ",
        )
        try:
            res = build_or_load_avatar(
                args.image,
                output_path=args.out,
                force=args.force,
                force_matting=args.force_matting,
                prefer_gpu=not args.cpu_only,
                grid_height=args.grid_height,
                max_tex_dim=args.tex_size,
                on_progress=printer,
            )
        except TaskCancelled:
            printer.close(success=False)
            print("[Importar] Cancelado: no se guardó nada.")
            return 130
        except BaseException:
            printer.close(success=False)
            raise
        printer.close()
        kind = "cuerpo completo" if res.is_full_body else "solo torso"
        origin = "caché" if res.cached else f"{res.vertex_count} vértices, {res.triangle_count} triángulos"
        print(
            f"[Importar] Listo -> {res.glb_path} | {origin} | tipo={kind} | "
            f"pose={'sí' if res.pose_detected else 'no'} | vistas={res.view_count} | "
            f"boca={'sí' if res.has_mouth else 'no'} | tiempo={res.elapsed_s:.2f}s"
        )
        for note in res.notes:
            print(f"[Importar] Aviso: {note}")
        return 0

    if args.command == "track":
        from curituber.app.track_runner import run_tracking_loop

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

    if args.command == "stream-setup":
        from curituber.output.platform_setup import build_streaming_guide

        target = None if args.target_os == "auto" else args.target_os
        guide = build_streaming_guide(target)
        print(f"[{guide.title}]")
        for line in guide.status_lines:
            print(f"  {line}")
        print()
        for line in guide.obs_lines:
            print(f"  {line}")
        if guide.copy_actions:
            print("\nSnippets / comandos útiles:")
            for label, payload in guide.copy_actions:
                print(f"\n# {label}\n{payload}")
        return 0

    if args.command == "switch":
        from curituber.app.avatar_switcher import request_live_switch

        cmd_path = request_live_switch(args.target)
        print(f"[Switch] Orden enviada ({args.target}) -> {cmd_path}")
        return 0

    if args.command == "swap-video":
        from curituber.app.video_picker_model import AvatarOption, parse_cli_target_specs
        from curituber.assets.mannequin import ensure_default_mannequin
        from curituber.avatar.catalog import list_cached_avatars
        from curituber.video import VideoSwapConfig, analyze_video_shots, swap_video

        cfg = VideoSwapConfig(
            mode=args.mode,
            prefer_gpu=not args.cpu_only,
            use_audio_lipsync=args.audio_lipsync,
            detect_scenes=not args.no_scenes,
            scene_threshold=args.scene_threshold,
            max_frames=args.max_frames,
            force_retrack=args.force_retrack,
            mask_stride=max(0, int(args.mask_stride)),
            inpaint_background=not args.no_inpaint,
            inpaint_stride=max(0, int(args.inpaint_stride)),
            enable_occlusion=not args.no_occlusion,
            occlusion_stride=max(0, int(args.occlusion_stride)),
            tint_strength=max(0.0, min(1.0, float(args.tint))),
            scale_margin=max(0.75, min(1.60, float(args.scale_margin))),
        )

        selected_targets = None
        if args.select or args.targets:
            if args.image is not None:
                default_glb = build_or_load_avatar(args.image).glb_path
            elif args.glb is not None:
                default_glb = Path(args.glb).resolve()
            else:
                default_glb = ensure_default_mannequin()

            _, shots, job = analyze_video_shots(
                args.video,
                detect_scenes=cfg.detect_scenes,
                scene_threshold=cfg.scene_threshold,
                max_frames=cfg.max_frames,
            )
            if args.targets:
                selected_targets = parse_cli_target_specs(
                    args.targets, shots, default_glb, default_mode=cfg.mode
                )
            else:
                from curituber.app.picker_process import pick_video_targets

                avatars: list[AvatarOption] = [AvatarOption(default_glb.stem, default_glb)]
                seen = {default_glb.resolve()}
                for entry in list_cached_avatars():
                    p = entry.path.resolve()
                    if p not in seen:
                        avatars.append(AvatarOption(entry.name, p))
                        seen.add(p)
                prev_targets = job.load_targets()
                selected_targets = pick_video_targets(
                    args.video,
                    shots,
                    avatars,
                    default_mode=cfg.mode,
                    initial_targets=prev_targets,
                    prefer_gpu=cfg.prefer_gpu,
                )
                if not selected_targets:
                    print("[Video] Selección cancelada: no se generó ningún video.")
                    return 1

        from curituber.app.progress_ui import StageProgressPrinter
        from curituber.video.contracts import VideoCancelled
        from curituber.video.io import probe_video
        from curituber.video.pipeline import preview_frame_count

        preview_frames = 0
        out_path = args.out
        if args.preview and args.preview > 0:
            preview_frames = preview_frame_count(probe_video(args.video), args.preview)
            if out_path is None:
                out_path = Path(args.video).with_name(f"{Path(args.video).stem}_curi_preview.mp4")
        # En terminal la barra se reescribe en la misma línea; en logs, una línea cada 25 %.
        printer = StageProgressPrinter(
            lambda line: print(line, flush=True),
            inline=sys.stdout.isatty(),
            width=shutil.get_terminal_size((100, 24)).columns - 1,
            indent="[Video] ",
        )
        try:
            res = swap_video(
                args.video,
                out_path,
                glb_path=args.glb,
                image_path=args.image,
                targets=selected_targets,
                config=cfg,
                on_status=lambda msg: printer.message(f"[Video] {msg}"),
                on_stage_progress=printer,
                preview_frames=preview_frames,
            )
        except VideoCancelled:
            printer.close(success=False)
            print("[Video] Cancelado. Lo ya calculado queda en caché para la próxima vez.")
            return 130
        printer.close()
        cache_tag = "tracks=CACHE" if res.cached_tracks else "tracks=NUEVOS"
        print(
            f"[Video] Listo -> {res.output_path} | planos={len(res.shots)} | "
            f"frames={res.frames_rendered} | {cache_tag} | tiempo={res.elapsed_s:.2f}s"
        )
        return 0

    if args.command == "avatar":
        from curituber.app.avatar_runner import run_avatar_loop

        device, mic_dev = _parse_devices(args)
        vcam_w, vcam_h = _parse_size(args.vcam_size)
        stats = run_avatar_loop(
            glb_path=args.glb,
            image_path=args.image,
            rebuild_avatar=args.rebuild_avatar,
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
            virtual_cam=args.virtual_cam,
            vcam_device=args.vcam_device,
            vcam_width=vcam_w,
            vcam_height=vcam_h,
            vcam_bg=args.vcam_bg,
            borderless=args.borderless,
            profile=args.profile,
        )
        vcam_extra = f" | vcam_frames={stats.vcam_frames}" if stats.vcam_frames else ""
        print(
            f"[Resumen] frames={stats.frames} | avg_fps={stats.avg_fps:.1f} | "
            f"avg_pipe={stats.avg_track_ms:.1f}ms | peak_rss={stats.peak_rss_mb:.1f}MB{vcam_extra}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
