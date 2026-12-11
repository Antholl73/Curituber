"""Caso de uso del Hito 2: tracking en vivo + retargeting + render de avatar 3D .glb."""

from __future__ import annotations

import os
from pathlib import Path
import time
import glfw
import numpy as np
import psutil

from curituber.assets.mannequin import ensure_default_mannequin
from curituber.avatar import build_or_load_avatar
from curituber.capture.audio import MicConfig, MicLipSync
from curituber.capture.camera import CameraConfig, WebcamCapture
from curituber.core.types import CalibrationState, RunStats
from curituber.render.avatar_scene import SkinnedAvatarRenderer
from curituber.render.glb_loader import load_glb_avatar
from curituber.render.overlay import draw_tracking_overlay
from curituber.render.video_quad import TexturedQuadRenderer
from curituber.render.window import GlfwWindow
from curituber.retarget.skeleton import DEFAULT_REST_DIRS, extract_finger_rest_dirs
from curituber.retarget.solver import HumanoidRetargeter
from curituber.tracking.pipeline import BodyFaceTracker


_BG_COLORS: dict[str, tuple[float, float, float, float]] = {
    "transparent": (0.0, 0.0, 0.0, 0.0),
    "green": (0.0, 0.85, 0.15, 1.0),
    "dark": (0.07, 0.08, 0.11, 1.0),
}
_BG_ORDER = ("transparent", "green", "dark")
_CAM_MODES = ("auto", "full", "upper")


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
) -> RunStats:
    """Ejecuta el pipeline completo del Hito 2 (tracking -> retargeting -> avatar 3D)."""
    if bg_mode not in _BG_COLORS:
        raise ValueError(f"Fondo inválido: {bg_mode}")
    if camera_framing not in _CAM_MODES:
        raise ValueError(f"Encuadre inválido: {camera_framing}")

    proc = psutil.Process(os.getpid())
    if image_path is not None:
        built = build_or_load_avatar(image_path, force=rebuild_avatar)
        status = "caché" if built.cached else f"generado en {built.elapsed_s:.2f}s"
        print(f"[Hito 3] Avatar desde {image_path.name} ({status}): {built.glb_path}")
        for note in built.notes:
            print(f"[Hito 3] Aviso: {note}")
        resolved_glb = built.glb_path
    elif glb_path is not None:
        resolved_glb = glb_path
    else:
        resolved_glb = ensure_default_mannequin()
    asset = load_glb_avatar(resolved_glb)
    finger_dirs = extract_finger_rest_dirs(asset.canonical_names, asset.rest_translations)
    retargeter = HumanoidRetargeter(rest_dirs={**DEFAULT_REST_DIRS, **finger_dirs})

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
    peak_rss_mb = 0.0
    t_start = time.perf_counter()
    t_last_log = t_start
    fps_ema = 0.0
    t_prev_frame = t_start

    calibration = CalibrationState()
    cur_bg = bg_mode
    cur_cam_mode = camera_framing
    pip_enabled = show_cam

    window: GlfwWindow | None = None
    avatar_renderer: SkinnedAvatarRenderer | None = None
    pip_quad: TexturedQuadRenderer | None = None
    overlay_buf: np.ndarray | None = None

    mic = MicLipSync(MicConfig(device=mic_device, gain=mic_gain)) if enable_mic else None
    if mic is not None:
        mic.start()

    try:
        with WebcamCapture(cam_cfg) as cam, BodyFaceTracker(
            pose_variant=pose_variant,
            enable_face=enable_face,
            hands_mode=hands_mode,
        ) as tracker:
            if not headless:
                window = GlfwWindow(
                    win_width,
                    win_height,
                    title="Curituber - Hito 2 (Avatar 3D)",
                    transparent=True,
                    vsync=False,
                )
                avatar_renderer = SkinnedAvatarRenderer(window.ctx, asset)
                pip_quad = TexturedQuadRenderer(window.ctx, cam.actual_width, cam.actual_height)
                print(
                    "[Hito 2] Controles: [C] Calibrar | [V] Cámara PIP | "
                    "[B] Fondo (transparent/green/dark) | [F] Encuadre | [Q/ESC] Salir"
                )

            try:
                while True:
                    if window is not None and window.should_close():
                        break
                    if max_frames > 0 and frames >= max_frames:
                        break

                    pair = cam.read_rgb()
                    if pair is None:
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

                    if window is not None:
                        if window.calibrate_pressed():
                            tracker.calibrate_neutral()
                            if tracking.pose_detected:
                                calibration.yaw_offset_deg = tracking.posture.body_yaw_deg
                                calibration.hip_offset_x = tracking.posture.hip_center_xy[0]
                            if tracking.face_detected and calibration.head_offset_deg is not None:
                                np.copyto(calibration.head_offset_deg, tracking.head_euler_deg)
                        if window.key_just_pressed(glfw.KEY_V):
                            pip_enabled = not pip_enabled
                        if window.key_just_pressed(glfw.KEY_B):
                            cur_bg = _BG_ORDER[(_BG_ORDER.index(cur_bg) + 1) % len(_BG_ORDER)]
                        if window.key_just_pressed(glfw.KEY_F):
                            cur_cam_mode = _CAM_MODES[
                                (_CAM_MODES.index(cur_cam_mode) + 1) % len(_CAM_MODES)
                            ]

                    dt = max(1e-6, t1 - t_prev_frame)
                    t_prev_frame = t1
                    inst_fps = 1.0 / dt
                    fps_ema = inst_fps if frames == 0 else (0.9 * fps_ema + 0.1 * inst_fps)

                    frames += 1
                    track_total_s += t1 - t0
                    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
                    if rss_mb > peak_rss_mb:
                        peak_rss_mb = rss_mb

                    if window is not None and avatar_renderer is not None:
                        fb_w, fb_h = window.begin_frame(_BG_COLORS[cur_bg])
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

                    if t1 - t_last_log >= 1.0:
                        avg_ms = (track_total_s / frames) * 1000.0
                        print(
                            f"[Hito 2] FPS={fps_ema:5.1f} | Pipe={avg_ms:4.1f}ms | "
                            f"RAM={rss_mb:5.1f}MB | Modo={tracking.posture.mode.value} "
                            f"(Piernas={pose.lower_body_blend:.2f}) | Fondo={cur_bg}"
                        )
                        t_last_log = t1
            finally:
                if pip_quad is not None:
                    pip_quad.release()
                if avatar_renderer is not None:
                    avatar_renderer.release()
                if window is not None:
                    window.close()
    finally:
        if mic is not None:
            mic.stop()

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    final_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    return RunStats(
        frames=frames,
        elapsed_s=elapsed_s,
        avg_fps=frames / elapsed_s,
        avg_track_ms=(track_total_s / max(1, frames)) * 1000.0,
        peak_rss_mb=peak_rss_mb,
        final_rss_mb=final_rss_mb,
    )
