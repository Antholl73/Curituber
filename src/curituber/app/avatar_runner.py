"""Caso de uso en vivo: tracking + retargeting + render 3D + cámara virtual / OBS."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import time

import glfw
import moderngl
import numpy as np
import psutil

from curituber.app.avatar_switcher import (
    AvatarRoster,
    AvatarSlot,
    consume_live_switch,
    swap_avatar_renderer,
)
from curituber.assets.mannequin import ensure_default_mannequin
from curituber.avatar import build_or_load_avatar
from curituber.capture.audio import MicConfig, MicLipSync
from curituber.capture.camera import CameraConfig, CameraLostError, WebcamCapture
from curituber.core.types import CalibrationState, RunStats
from curituber.output.virtual_cam import (
    VCAM_BG_COLORS,
    VCAM_BG_ORDER,
    OffscreenFrameReader,
    VirtualCamConfig,
    VirtualCamSink,
)
from curituber.render.avatar_layer import AvatarLayer, fit_viewport
from curituber.render.avatar_scene import SkinnedAvatarRenderer
from curituber.render.gl_device import create_headless_context
from curituber.render.overlay import draw_tracking_overlay
from curituber.render.video_quad import TexturedQuadRenderer
from curituber.render.window import GlfwWindow
from curituber.retarget.face_expression import capture_face_neutral
from curituber.retarget.solver import HumanoidRetargeter
from curituber.tracking.pipeline import BodyFaceTracker

_BG_COLORS: dict[str, tuple[float, float, float, float]] = {
    "transparent": (0.0, 0.0, 0.0, 0.0),
    "green": (0.0, 0.85, 0.15, 1.0),
    "dark": (0.07, 0.08, 0.11, 1.0),
}
_BG_ORDER = ("transparent", "green", "dark")
_CAM_MODES = ("auto", "stream", "upper", "full")
# Teclas 0-9 de la ventana -> slot del avatar (GLFW numera KEY_0..KEY_9 de forma consecutiva).
_SLOT_KEYS: tuple[tuple[int, int], ...] = tuple((glfw.KEY_0 + n, n) for n in range(10))
# Cada cuánto se mira si `curituber switch` dejó una orden (un `stat` cada 100 ms, no por frame).
_CMD_POLL_INTERVAL_S = 0.10


def _next_option(options: tuple[str, ...], current: str) -> str:
    """Siguiente valor de una lista cíclica (fondo, encuadre...)."""
    return options[(options.index(current) + 1) % len(options)]


def _print_avatar_roster(roster: AvatarRoster) -> None:
    """Muestra en consola los avatares accesibles con las teclas 0-9 durante la sesión."""
    visible = [slot for slot in roster.slots if slot.slot <= 9]
    summary = " | ".join(f"[{slot.slot}] {slot.label}" for slot in visible)
    extra = len(roster.slots) - len(visible)
    suffix = f" (+{extra} más con N/P)" if extra > 0 else ""
    print(f"[Avatar] Slots en vivo: {summary}{suffix}")


def _handle_window_swap_key(window: GlfwWindow, roster: AvatarRoster) -> AvatarSlot | None:
    """Avatar pedido con N/P (siguiente/anterior) o con una tecla 0-9; None si no se pulsó nada."""
    if window.key_just_pressed(glfw.KEY_N) or window.key_just_pressed(glfw.KEY_RIGHT_BRACKET):
        return roster.step(1)
    if window.key_just_pressed(glfw.KEY_P) or window.key_just_pressed(glfw.KEY_LEFT_BRACKET):
        return roster.step(-1)
    for key_code, slot_num in _SLOT_KEYS:
        if window.key_just_pressed(key_code):
            roster.refresh()
            return roster.select_cached_slot(slot_num)
    return None


def _apply_avatar_swap(
    target: AvatarSlot,
    roster: AvatarRoster,
    render_ctx: moderngl.Context | None,
    retargeter: HumanoidRetargeter,
    current_renderer: SkinnedAvatarRenderer | None,
    proc: psutil.Process,
) -> SkinnedAvatarRenderer | None:
    """Cambia al avatar `target`; si falla, vuelve al anterior (o al maniquí) sin cortar el vivo."""
    if target.path == roster.current_path and current_renderer is not None:
        return current_renderer
    t0 = time.perf_counter()
    prev_path = roster.current_path
    try:
        next_renderer, verts = swap_avatar_renderer(
            render_ctx,
            target.path,
            retargeter,
            current_renderer,
        )
    except Exception as exc:  # noqa: BLE001 - un .glb dañado no debe tumbar la transmisión
        print(f"[Avatar] Error al cambiar a {target.path.name}: {exc}")
        fallback_path = prev_path if prev_path.is_file() else ensure_default_mannequin()
        roster.current_path = fallback_path.resolve()
        try:
            fallback_renderer, _ = swap_avatar_renderer(
                render_ctx,
                roster.current_path,
                retargeter,
                None,
            )
            return fallback_renderer
        except Exception:  # noqa: BLE001 - sin avatar se sigue transmitiendo el fondo
            return None
    roster.current_path = target.path.resolve()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    print(
        f"[Avatar] Activo [{target.slot}] {target.label} "
        f"({verts} verts, {elapsed_ms:.0f} ms, RSS={rss_mb:.1f} MB)"
    )
    return next_renderer


def _print_profile_report(stats: RunStats, *, vcam_device: str | None) -> None:
    """Informe de `--profile`: RAM (pico y final), FPS y latencia."""
    delta_mb = stats.final_rss_mb - stats.baseline_rss_mb
    budget = "OK (< 500 MB)" if stats.peak_rss_mb < 500.0 else "ALTO (>= 500 MB)"
    print("[Perfilado] Resumen de sesión en tiempo real:")
    print(f"  Frames        : {stats.frames} en {stats.elapsed_s:.2f}s ({stats.avg_fps:.1f} FPS)")
    print(
        f"  Latencia med. : tracking={stats.avg_track_ms:.1f}ms | "
        f"render={stats.avg_render_ms:.2f}ms | vcam={stats.avg_vcam_ms:.2f}ms"
    )
    print(
        f"  Memoria RSS   : base={stats.baseline_rss_mb:.1f}MB | "
        f"pico={stats.peak_rss_mb:.1f}MB | final={stats.final_rss_mb:.1f}MB | "
        f"crecimiento={delta_mb:+.1f}MB [{budget}]"
    )
    if vcam_device:
        print(f"  Cámara virtual: {vcam_device} ({stats.vcam_frames} frames enviados)")


def run_avatar_loop(
    glb_path: Path | None = None,
    image_path: Path | None = None,
    rebuild_avatar: bool = False,
    device: int | str = 0,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    fourcc: str = "MJPG",
    pose_variant: str = "lite",
    enable_face: bool = True,
    hands_mode: str = "auto",
    enable_mic: bool = True,
    mic_device: int | str | None = None,
    mic_gain: float = 1.0,
    bg_mode: str = "transparent",
    show_cam: bool = False,
    camera_framing: str = "auto",
    win_width: int = 960,
    win_height: int = 720,
    headless: bool = False,
    max_frames: int = 0,
    mirror: bool = True,
    virtual_cam: bool = False,
    vcam_device: str | None = None,
    vcam_width: int = 960,
    vcam_height: int = 720,
    vcam_bg: str = "green",
    borderless: bool = False,
    profile: bool = False,
) -> RunStats:
    """Bucle en vivo completo: tracking -> retargeting -> avatar 3D -> ventana / cámara virtual."""
    if bg_mode not in _BG_COLORS:
        raise ValueError(f"Fondo inválido: {bg_mode}")
    if camera_framing not in _CAM_MODES:
        raise ValueError(f"Encuadre inválido: {camera_framing}")
    if vcam_bg not in VCAM_BG_COLORS:
        raise ValueError(f"Fondo de cámara virtual inválido: {vcam_bg}")

    proc = psutil.Process(os.getpid())
    if image_path is not None:
        built = build_or_load_avatar(image_path, force=rebuild_avatar)
        status = "caché" if built.cached else f"generado en {built.elapsed_s:.2f}s"
        print(f"[Avatar] Desde {image_path.name} ({status}): {built.glb_path}")
        for note in built.notes:
            print(f"[Avatar] Aviso: {note}")
        resolved_glb = built.glb_path
    elif glb_path is not None:
        resolved_glb = glb_path
    else:
        resolved_glb = ensure_default_mannequin()
    roster = AvatarRoster(resolved_glb)
    retargeter = HumanoidRetargeter()

    cam_cfg = CameraConfig(
        device=device,
        width=width,
        height=height,
        fps=fps,
        fourcc=fourcc,
        mirror=mirror,
    )

    frames = 0
    track_total_s = 0.0
    render_total_s = 0.0
    vcam_total_s = 0.0
    baseline_rss_mb = 0.0
    peak_rss_mb = 0.0
    t_start = time.perf_counter()
    t_last_log = t_start
    fps_ema = 0.0
    t_prev_frame = t_start

    calibration = CalibrationState()
    cur_bg = bg_mode
    cur_vcam_bg = vcam_bg
    cur_cam_mode = camera_framing
    pip_enabled = show_cam

    window: GlfwWindow | None = None
    egl_ctx: moderngl.Context | None = None
    avatar_renderer: SkinnedAvatarRenderer | None = None
    pip_quad: TexturedQuadRenderer | None = None
    vcam_sink: VirtualCamSink | None = None
    vcam_reader: OffscreenFrameReader | None = None
    avatar_layer: AvatarLayer | None = None
    vcam_active_dev: str | None = None
    overlay_buf: np.ndarray | None = None

    mic = MicLipSync(MicConfig(device=mic_device, gain=mic_gain)) if enable_mic else None
    if mic is not None:
        mic.start()

    try:
        # Todo lo que se abre se apunta en `stack` y se cierra al salir, también si algo falla al
        # arrancar: antes, si la cámara virtual no abría, la ventana 3D quedaba abierta y el
        # siguiente intento fallaba con «glXGetCurrentContext: cannot detect OpenGL context».
        with contextlib.ExitStack() as stack:
            cam = stack.enter_context(WebcamCapture(cam_cfg))
            tracker = stack.enter_context(
                BodyFaceTracker(
                    pose_variant=pose_variant,
                    enable_face=enable_face,
                    hands_mode=hands_mode,
                )
            )
            render_ctx: moderngl.Context | None = None
            if not headless:
                window = GlfwWindow(
                    win_width,
                    win_height,
                    title="Curituber",
                    transparent=True,
                    vsync=False,
                    app_id="curituber",
                    decorated=not borderless,
                )
                stack.callback(window.close)
                render_ctx = window.ctx
                pip_quad = TexturedQuadRenderer(render_ctx, cam.actual_width, cam.actual_height)
                stack.callback(pip_quad.release)
            elif virtual_cam:
                # Sin ventana: en la gráfica integrada, para no despertar la NVIDIA por un avatar.
                egl_ctx = create_headless_context()
                stack.callback(egl_ctx.release)
                render_ctx = egl_ctx

            avatar_renderer, _ = swap_avatar_renderer(
                render_ctx,
                resolved_glb,
                retargeter,
                None,
            )

            def _release_active_renderer() -> None:
                """El renderer cambia con cada cambio de avatar: se libera el activo al salir."""
                if avatar_renderer is not None:
                    avatar_renderer.release()

            stack.callback(_release_active_renderer)
            consume_live_switch()

            if virtual_cam:
                if render_ctx is None:
                    raise RuntimeError("No hay contexto OpenGL disponible para la cámara virtual.")
                vcam_sink = VirtualCamSink(
                    VirtualCamConfig(
                        width=vcam_width,
                        height=vcam_height,
                        fps=fps,
                        device=vcam_device,
                        bg_mode=cur_vcam_bg,
                    )
                )
                vcam_active_dev = vcam_sink.open()
                stack.callback(vcam_sink.close)
                vcam_reader = OffscreenFrameReader(render_ctx, vcam_width, vcam_height)
                stack.callback(vcam_reader.release)
                # El avatar se dibuja una sola vez por frame en esta capa y se copia a la cámara
                # virtual y a la ventana (antes se dibujaba dos veces).
                avatar_layer = AvatarLayer(render_ctx, vcam_reader.width, vcam_reader.height)
                stack.callback(avatar_layer.release)
                print(
                    f"[VCam] Activa en {vcam_active_dev} "
                    f"({vcam_width}x{vcam_height}@{fps}fps, fondo={cur_vcam_bg})"
                )

            if window is not None:
                vcam_hint = " | [O] Fondo VCam" if vcam_sink is not None else ""
                print(
                    "[Curituber] Controles: [C] Calibrar | [V] Cámara PIP | "
                    "[B] Fondo (transparent/green/dark) | [F] Encuadre "
                    f"(auto/stream/upper/full){vcam_hint} | "
                    "[1-9/0/N/P] Cambiar avatar | [Q/ESC] Salir"
                )
                _print_avatar_roster(roster)
            elif virtual_cam:
                _print_avatar_roster(roster)

            baseline_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            peak_rss_mb = baseline_rss_mb
            t_last_cmd_poll = time.perf_counter()

            try:
                while True:
                    if window is not None and window.should_close():
                        break
                    if max_frames > 0 and frames >= max_frames:
                        break

                    pair = cam.read_rgb()
                    if pair is None:
                        if cam.lost:
                            raise CameraLostError()
                        if window is not None:  # Q/ESC siguen funcionando aunque no haya imagen
                            window.poll_events()
                        continue
                    _, rgb = pair

                    mic_state = mic.read() if mic is not None else None
                    mic_open = mic_state.mouth_open if mic_state is not None else 0.0
                    mic_active = mic_state.active if mic_state is not None else False

                    t0 = time.perf_counter()
                    tracking = tracker.process_rgb(
                        rgb,
                        timestamp_s=t0,
                        mic_mouth_open=mic_open,
                    )
                    pose = retargeter.solve(tracking, calibration=calibration)
                    t1 = time.perf_counter()

                    swap_target: AvatarSlot | None = None
                    if window is not None:
                        if window.calibrate_pressed():
                            tracker.calibrate_neutral()
                            if tracking.pose_detected:
                                calibration.yaw_offset_deg = tracking.posture.body_yaw_deg
                                calibration.hip_offset_x = tracking.posture.hip_center_xy[0]
                            if tracking.face_detected and calibration.head_offset_deg is not None:
                                np.copyto(calibration.head_offset_deg, tracking.head_euler_deg)
                            neutral = capture_face_neutral(tracking)
                            if neutral is not None:  # Tu cara seria pasa a ser la neutra
                                calibration.face_neutral = neutral
                        if window.key_just_pressed(glfw.KEY_V):
                            pip_enabled = not pip_enabled
                        if window.key_just_pressed(glfw.KEY_B):
                            cur_bg = _next_option(_BG_ORDER, cur_bg)
                        if window.key_just_pressed(glfw.KEY_F):
                            cur_cam_mode = _next_option(_CAM_MODES, cur_cam_mode)
                        if vcam_sink is not None and window.key_just_pressed(glfw.KEY_O):
                            cur_vcam_bg = _next_option(VCAM_BG_ORDER, cur_vcam_bg)
                        swap_target = _handle_window_swap_key(window, roster)

                    now_cmd = time.perf_counter()
                    if swap_target is None and (now_cmd - t_last_cmd_poll) >= _CMD_POLL_INTERVAL_S:
                        t_last_cmd_poll = now_cmd
                        ext_target = consume_live_switch()
                        if ext_target is not None:
                            swap_target = roster.resolve_target(ext_target)
                            if swap_target is None:
                                print(f"[Avatar] Objetivo de cambio no encontrado: '{ext_target}'")

                    if swap_target is not None:
                        avatar_renderer = _apply_avatar_swap(
                            swap_target,
                            roster,
                            render_ctx,
                            retargeter,
                            avatar_renderer,
                            proc,
                        )

                    dt = max(1e-6, t1 - t_prev_frame)
                    t_prev_frame = t1
                    inst_fps = 1.0 / dt
                    fps_ema = inst_fps if frames == 0 else (0.9 * fps_ema + 0.1 * inst_fps)

                    frames += 1
                    track_total_s += t1 - t0
                    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
                    peak_rss_mb = max(peak_rss_mb, rss_mb)

                    if (
                        vcam_sink is not None
                        and vcam_reader is not None
                        and avatar_layer is not None
                        and avatar_renderer is not None
                    ):
                        tv0 = time.perf_counter()
                        avatar_layer.begin()
                        avatar_renderer.render(
                            pose,
                            aspect=avatar_layer.aspect,
                            camera_mode=cur_cam_mode,
                        )
                        vcam_reader.begin(VCAM_BG_COLORS[cur_vcam_bg])
                        avatar_layer.composite(
                            (0, 0, vcam_reader.width, vcam_reader.height),
                            VCAM_BG_COLORS[cur_vcam_bg],
                            flip=True,  # Filas de arriba abajo: se leen sin voltear en NumPy
                        )
                        vcam_sink.send_rgb(vcam_reader.read_rgb_top_down())
                        vcam_total_s += time.perf_counter() - tv0

                    if window is not None and avatar_renderer is not None:
                        tr0 = time.perf_counter()
                        fb_w, fb_h = window.begin_frame(_BG_COLORS[cur_bg])
                        if avatar_layer is not None:
                            # Con cámara virtual: la ventana muestra la capa ya dibujada, tal cual
                            # la recibe OBS (con bandas si la ventana tiene otra proporción).
                            avatar_layer.composite(
                                fit_viewport(fb_w, fb_h, avatar_layer.width, avatar_layer.height),
                                _BG_COLORS[cur_bg],
                            )
                        else:
                            avatar_renderer.render(
                                pose,
                                aspect=fb_w / max(1, fb_h),
                                camera_mode=cur_cam_mode,
                            )
                        if pip_enabled and pip_quad is not None:
                            if overlay_buf is None or overlay_buf.shape != rgb.shape:
                                overlay_buf = np.empty_like(rgb)
                            np.copyto(overlay_buf, rgb)
                            draw_tracking_overlay(
                                overlay_buf,
                                tracking,
                                fps_ema,
                                rss_mb,
                                calibration=calibration,
                                mic_active=mic_active,
                            )
                            pip_w = max(160, fb_w // 4)
                            pip_h = int(pip_w * cam.actual_height / max(1, cam.actual_width))
                            window.ctx.viewport = (fb_w - pip_w - 12, 12, pip_w, pip_h)
                            pip_quad.draw_rgb(overlay_buf)
                        window.end_frame()
                        render_total_s += time.perf_counter() - tr0

                    if t1 - t_last_log >= 1.0:
                        avg_ms = (track_total_s / frames) * 1000.0
                        vcam_tag = f" | VCam={cur_vcam_bg}" if vcam_sink is not None else ""
                        print(
                            f"[Curituber] FPS={fps_ema:5.1f} | Pipe={avg_ms:4.1f}ms | "
                            f"RAM={rss_mb:5.1f}MB | Modo={tracking.posture.mode.value} "
                            f"(Piernas={pose.lower_body_blend:.2f}) | Fondo={cur_bg}{vcam_tag}"
                        )
                        t_last_log = t1
            except KeyboardInterrupt:  # Ctrl+C en la terminal termina como cerrar la ventana
                pass
    finally:
        if mic is not None:
            mic.stop()

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    final_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    stats = RunStats(
        frames=frames,
        elapsed_s=elapsed_s,
        avg_fps=frames / elapsed_s,
        avg_track_ms=(track_total_s / max(1, frames)) * 1000.0,
        peak_rss_mb=peak_rss_mb,
        final_rss_mb=final_rss_mb,
        baseline_rss_mb=baseline_rss_mb,
        avg_render_ms=(render_total_s / max(1, frames)) * 1000.0,
        avg_vcam_ms=(vcam_total_s / max(1, frames)) * 1000.0,
        vcam_frames=vcam_sink.frames_sent if vcam_sink is not None else 0,
    )
    if profile:
        _print_profile_report(stats, vcam_device=vcam_active_dev)
    return stats
