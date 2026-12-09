"""Ventana de diagnóstico ligera con GLFW + ModernGL y bucle de Hito 1."""

from __future__ import annotations

from dataclasses import dataclass
import os
import time
import cv2
import glfw
import moderngl
import numpy as np
import psutil

from curituber.camera import CameraConfig, WebcamCapture
from curituber.posture import PostureMode
from curituber.tracker import (
    HAND_CONNECTIONS,
    POSE_CONNECTIONS,
    BodyFaceTracker,
    TrackingFrame,
)


_VERT_SHADER = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = vec2(in_uv.x, 1.0 - in_uv.y);
}
"""

_FRAG_SHADER = """
#version 330 core
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 frag_color;
void main() {
    frag_color = texture(u_tex, v_uv);
}
"""


@dataclass
class RunStats:
    """Resumen de rendimiento al cerrar el bucle de seguimiento."""

    frames: int
    elapsed_s: float
    avg_fps: float
    avg_track_ms: float
    peak_rss_mb: float
    final_rss_mb: float


def _draw_hand_skeleton(
    canvas_rgb: np.ndarray,
    hand_image: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    h, w = canvas_rgb.shape[:2]
    for a, b in HAND_CONNECTIONS:
        p1 = (int(hand_image[a, 0] * w), int(hand_image[a, 1] * h))
        p2 = (int(hand_image[b, 0] * w), int(hand_image[b, 1] * h))
        cv2.line(canvas_rgb, p1, p2, color, 2, cv2.LINE_AA)
    for j in range(21):
        cx = int(hand_image[j, 0] * w)
        cy = int(hand_image[j, 1] * h)
        cv2.circle(canvas_rgb, (cx, cy), 3, color, -1, cv2.LINE_AA)


def draw_tracking_overlay(canvas_rgb: np.ndarray, frame: TrackingFrame, fps: float, rss_mb: float) -> None:
    """Dibuja esqueleto, manos, estado de postura y telemetría sobre un buffer RGB."""
    h, w = canvas_rgb.shape[:2]

    if frame.pose_detected:
        for a, b in POSE_CONNECTIONS:
            if frame.pose_visibility[a] < 0.35 or frame.pose_visibility[b] < 0.35:
                continue
            p1 = (int(frame.pose_image[a, 0] * w), int(frame.pose_image[a, 1] * h))
            p2 = (int(frame.pose_image[b, 0] * w), int(frame.pose_image[b, 1] * h))
            cv2.line(canvas_rgb, p1, p2, (80, 240, 180), 2, cv2.LINE_AA)

        for idx in range(33):
            vis = float(frame.pose_visibility[idx])
            if vis < 0.35:
                continue
            cx = int(frame.pose_image[idx, 0] * w)
            cy = int(frame.pose_image[idx, 1] * h)
            color = (255, 220, 70) if idx >= 25 else (90, 200, 255)
            cv2.circle(canvas_rgb, (cx, cy), 4, color, -1, cv2.LINE_AA)

    if frame.left_hand_detected:
        _draw_hand_skeleton(canvas_rgb, frame.left_hand_image, (100, 230, 255))
    if frame.right_hand_detected:
        _draw_hand_skeleton(canvas_rgb, frame.right_hand_image, (255, 140, 210))

    mode = frame.posture.mode
    if mode == PostureMode.FULL_BODY:
        mode_color = (90, 255, 130)
        mode_label = f"CUERPO COMPLETO | Piernas: ON ({frame.posture.lower_body_blend:.2f})"
    elif mode == PostureMode.UPPER_BODY:
        mode_color = (255, 200, 80)
        mode_label = f"SOLO TORSO | Piernas: OFF ({frame.posture.lower_body_blend:.2f})"
    else:
        mode_color = (255, 90, 90)
        mode_label = "SIN PERSONA EN CAMARA"

    cv2.rectangle(canvas_rgb, (8, 8), (420, 128), (15, 18, 24), -1)
    cv2.putText(
        canvas_rgb,
        mode_label,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        mode_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_rgb,
        f"FPS: {fps:5.1f} | RAM: {rss_mb:5.1f} MB | Yaw: {frame.posture.body_yaw_deg:+5.1f} deg",
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 235, 245),
        1,
        cv2.LINE_AA,
    )
    lh_txt = f"{frame.left_hand_openness:.1f}" if frame.left_hand_detected else "--"
    rh_txt = f"{frame.right_hand_openness:.1f}" if frame.right_hand_detected else "--"
    cv2.putText(
        canvas_rgb,
        f"Manos (apertura): IZQ[{lh_txt}] DER[{rh_txt}]",
        (16, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (170, 245, 220),
        1,
        cv2.LINE_AA,
    )
    jaw = frame.face_blendshapes.get("jawOpen", 0.0)
    blink_l = frame.face_blendshapes.get("eyeBlinkLeft", 0.0)
    blink_r = frame.face_blendshapes.get("eyeBlinkRight", 0.0)
    cv2.putText(
        canvas_rgb,
        f"Cara: {'OK' if frame.face_detected else '--'} | Boca:{jaw:.2f} Ojos:{blink_l:.2f}/{blink_r:.2f}",
        (16, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )


class GlfwPreviewWindow:
    """Ventana GLFW + ModernGL mínima para mostrar un frame RGB en Wayland/X11."""

    def __init__(self, width: int, height: int, title: str = "Curituber - Hito 1 (Tracker)") -> None:
        if not glfw.init():
            raise RuntimeError("No se pudo inicializar GLFW (¿sesión gráfica activa?)")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

        window = glfw.create_window(width, height, title, None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError("No se pudo crear la ventana GLFW")

        glfw.make_context_current(window)
        glfw.swap_interval(0)  # Sin bloqueo artificial mientras medimos latencia real

        self._window = window
        self._ctx = moderngl.create_context()
        self._prog = self._ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)

        vertices = np.array(
            [
                -1.0, -1.0, 0.0, 0.0,
                 1.0, -1.0, 1.0, 0.0,
                -1.0,  1.0, 0.0, 1.0,
                 1.0,  1.0, 1.0, 1.0,
            ],
            dtype="f4",
        )
        self._vbo = self._ctx.buffer(vertices.tobytes())
        self._vao = self._ctx.vertex_array(self._prog, [(self._vbo, "2f 2f", "in_pos", "in_uv")])
        self._texture = self._ctx.texture((width, height), 3)
        self._texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._tex_size = (width, height)

    def should_close(self) -> bool:
        if glfw.window_should_close(self._window):
            return True
        return (
            glfw.get_key(self._window, glfw.KEY_ESCAPE) == glfw.PRESS
            or glfw.get_key(self._window, glfw.KEY_Q) == glfw.PRESS
        )

    def render_rgb(self, rgb_frame: np.ndarray) -> None:
        h, w = rgb_frame.shape[:2]
        if (w, h) != self._tex_size:
            self._texture.release()
            self._texture = self._ctx.texture((w, h), 3)
            self._texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._tex_size = (w, h)

        fb_w, fb_h = glfw.get_framebuffer_size(self._window)
        self._ctx.viewport = (0, 0, max(1, fb_w), max(1, fb_h))
        self._texture.write(memoryview(np.ascontiguousarray(rgb_frame)))
        self._texture.use(location=0)
        self._ctx.clear(0.05, 0.05, 0.07, 1.0)
        self._vao.render(moderngl.TRIANGLE_STRIP)
        glfw.swap_buffers(self._window)
        glfw.poll_events()

    def close(self) -> None:
        self._texture.release()
        self._vbo.release()
        self._vao.release()
        self._prog.release()
        self._ctx.release()
        glfw.destroy_window(self._window)
        glfw.terminate()

    def __enter__(self) -> GlfwPreviewWindow:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def run_tracking_loop(
    device: int | str = 0,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    fourcc: str = "MJPG",
    pose_variant: str = "lite",
    enable_face: bool = True,
    hands_mode: str = "auto",
    headless: bool = False,
    max_frames: int = 0,
    mirror: bool = True,
) -> RunStats:
    """Ejecuta el bucle del Hito 1 midiendo FPS, latencia y consumo de RAM."""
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

    window: GlfwPreviewWindow | None = None
    overlay_buf: np.ndarray | None = None

    with WebcamCapture(cam_cfg) as cam, BodyFaceTracker(
        pose_variant=pose_variant,
        enable_face=enable_face,
        hands_mode=hands_mode,
    ) as tracker:
        if not headless:
            window = GlfwPreviewWindow(cam.actual_width, cam.actual_height)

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

                t0 = time.perf_counter()
                result = tracker.process_rgb(rgb, timestamp_s=t0)
                t1 = time.perf_counter()

                dt = max(1e-6, t1 - t_prev_frame)
                t_prev_frame = t1
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if frames == 0 else (0.9 * fps_ema + 0.1 * inst_fps)

                frames += 1
                track_total_s += t1 - t0
                rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
                if rss_mb > peak_rss_mb:
                    peak_rss_mb = rss_mb

                if window is not None:
                    if overlay_buf is None or overlay_buf.shape != rgb.shape:
                        overlay_buf = np.empty_like(rgb)
                    np.copyto(overlay_buf, rgb)
                    draw_tracking_overlay(overlay_buf, result, fps_ema, rss_mb)
                    window.render_rgb(overlay_buf)

                if t1 - t_last_log >= 1.0:
                    avg_ms = (track_total_s / frames) * 1000.0
                    hands_cnt = int(result.left_hand_detected) + int(result.right_hand_detected)
                    print(
                        f"[Hito 1] FPS={fps_ema:5.1f} | Track={avg_ms:4.1f}ms | "
                        f"RAM={rss_mb:5.1f}MB | Modo={result.posture.mode.value} "
                        f"(Piernas={result.posture.lower_body_blend:.2f}) | "
                        f"Manos={hands_cnt}/2 | Yaw={result.posture.body_yaw_deg:+5.1f}°"
                    )
                    t_last_log = t1
        finally:
            if window is not None:
                window.close()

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
