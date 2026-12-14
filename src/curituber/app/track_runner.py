"""Caso de uso del Hito 1: bucle de captura, tracking 3D y vista previa."""

from __future__ import annotations

import os
import time

import numpy as np
import psutil

from curituber.capture.audio import MicConfig, MicLipSync
from curituber.capture.camera import CameraConfig, CameraLostError, WebcamCapture
from curituber.core.types import CalibrationState, RunStats
from curituber.render.overlay import draw_tracking_overlay
from curituber.render.video_quad import TexturedQuadRenderer
from curituber.render.window import GlfwWindow
from curituber.tracking.pipeline import BodyFaceTracker


def run_tracking_loop(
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
    headless: bool = False,
    max_frames: int = 0,
    mirror: bool = True,
) -> RunStats:
    """Ejecuta el pipeline de tracking en vivo midiendo FPS, latencia y RAM."""
    proc = psutil.Process(os.getpid())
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
    window: GlfwWindow | None = None
    quad: TexturedQuadRenderer | None = None
    overlay_buf: np.ndarray | None = None

    mic = MicLipSync(MicConfig(device=mic_device, gain=mic_gain)) if enable_mic else None
    if mic is not None:
        mic.start()

    try:
        with (
            WebcamCapture(cam_cfg) as cam,
            BodyFaceTracker(
                pose_variant=pose_variant,
                enable_face=enable_face,
                hands_mode=hands_mode,
            ) as tracker,
        ):
            if not headless:
                window = GlfwWindow(
                    cam.actual_width,
                    cam.actual_height,
                    title="Curituber - Hito 1 (Tracker)",
                )
                quad = TexturedQuadRenderer(window.ctx, cam.actual_width, cam.actual_height)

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
                    result = tracker.process_rgb(
                        rgb,
                        timestamp_s=t0,
                        mic_mouth_open=mic_open,
                    )
                    t1 = time.perf_counter()

                    if window is not None and window.calibrate_pressed():
                        tracker.calibrate_neutral()
                        if result.pose_detected:
                            calibration.yaw_offset_deg = result.posture.body_yaw_deg
                            calibration.hip_offset_x = result.posture.hip_center_xy[0]
                        if result.face_detected and calibration.head_offset_deg is not None:
                            np.copyto(calibration.head_offset_deg, result.head_euler_deg)

                    dt = max(1e-6, t1 - t_prev_frame)
                    t_prev_frame = t1
                    inst_fps = 1.0 / dt
                    fps_ema = inst_fps if frames == 0 else (0.9 * fps_ema + 0.1 * inst_fps)

                    frames += 1
                    track_total_s += t1 - t0
                    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
                    peak_rss_mb = max(peak_rss_mb, rss_mb)

                    if window is not None and quad is not None:
                        if overlay_buf is None or overlay_buf.shape != rgb.shape:
                            overlay_buf = np.empty_like(rgb)
                        np.copyto(overlay_buf, rgb)
                        draw_tracking_overlay(
                            overlay_buf,
                            result,
                            fps_ema,
                            rss_mb,
                            calibration=calibration,
                            mic_active=mic_active,
                        )
                        window.begin_frame()
                        quad.draw_rgb(overlay_buf)
                        window.end_frame()

                    if t1 - t_last_log >= 1.0:
                        avg_ms = (track_total_s / frames) * 1000.0
                        hands_cnt = int(result.left_hand_detected) + int(result.right_hand_detected)
                        print(
                            f"[Hito 1] FPS={fps_ema:5.1f} | Track={avg_ms:4.1f}ms | "
                            f"RAM={rss_mb:5.1f}MB | Modo={result.posture.mode.value} "
                            f"(Piernas={result.posture.lower_body_blend:.2f}) | "
                            f"CaderaSway={result.posture.hip_sway:+.2f} | "
                            f"Manos={hands_cnt}/2 | BocaEfec={result.mouth_open_effective:.2f}"
                        )
                        t_last_log = t1
            except KeyboardInterrupt:  # Ctrl+C en la terminal termina como cerrar la ventana
                pass
            finally:
                if quad is not None:
                    quad.release()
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
