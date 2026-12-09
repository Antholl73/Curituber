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

from curituber.audio import MicConfig, MicLipSync
from curituber.camera import CameraConfig, WebcamCapture
from curituber.posture import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    PostureMode,
)
from curituber.tracker import (
    FACE_EYEBROW_CONNECTIONS,
    FACE_EYE_CONNECTIONS,
    FACE_IRIS_CONNECTIONS,
    FACE_LIPS_CONNECTIONS,
    FACE_OVAL_CONNECTIONS,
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


def _draw_connections(
    canvas_rgb: np.ndarray,
    points_norm: np.ndarray,
    connections: tuple[tuple[int, int], ...],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    h, w = canvas_rgb.shape[:2]
    for a, b in connections:
        p1 = (int(points_norm[a, 0] * w), int(points_norm[a, 1] * h))
        p2 = (int(points_norm[b, 0] * w), int(points_norm[b, 1] * h))
        cv2.line(canvas_rgb, p1, p2, color, thickness, cv2.LINE_AA)


def _draw_hand_skeleton(
    canvas_rgb: np.ndarray,
    hand_image: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    h, w = canvas_rgb.shape[:2]
    _draw_connections(canvas_rgb, hand_image, HAND_CONNECTIONS, color, thickness=2)
    for j in range(21):
        cx = int(hand_image[j, 0] * w)
        cy = int(hand_image[j, 1] * h)
        cv2.circle(canvas_rgb, (cx, cy), 3, color, -1, cv2.LINE_AA)


def _draw_face_contours(canvas_rgb: np.ndarray, face_image: np.ndarray) -> None:
    _draw_connections(canvas_rgb, face_image, FACE_OVAL_CONNECTIONS, (95, 135, 145), thickness=1)
    _draw_connections(canvas_rgb, face_image, FACE_EYEBROW_CONNECTIONS, (120, 230, 255), thickness=1)
    _draw_connections(canvas_rgb, face_image, FACE_EYE_CONNECTIONS, (110, 195, 255), thickness=1)
    _draw_connections(canvas_rgb, face_image, FACE_IRIS_CONNECTIONS, (255, 235, 80), thickness=1)
    _draw_connections(canvas_rgb, face_image, FACE_LIPS_CONNECTIONS, (255, 130, 140), thickness=2)


def draw_tracking_overlay(
    canvas_rgb: np.ndarray,
    frame: TrackingFrame,
    fps: float,
    rss_mb: float,
    yaw_offset_deg: float = 0.0,
    head_offset_deg: np.ndarray | None = None,
    hip_offset_xy: tuple[float, float] = (0.5, 0.5),
    mic_active: bool = False,
) -> None:
    """Dibuja esqueleto, cadera, manos, cara, lip-sync y telemetría sobre un buffer RGB."""
    h, w = canvas_rgb.shape[:2]

    if frame.pose_detected:
        for a, b in POSE_CONNECTIONS:
            min_vis = 0.18 if (a in (LEFT_HIP, RIGHT_HIP) or b in (LEFT_HIP, RIGHT_HIP)) else 0.35
            if frame.pose_visibility[a] < min_vis or frame.pose_visibility[b] < min_vis:
                continue
            p1 = (int(frame.pose_image[a, 0] * w), int(frame.pose_image[a, 1] * h))
            p2 = (int(frame.pose_image[b, 0] * w), int(frame.pose_image[b, 1] * h))
            line_color = (255, 195, 70) if (a == LEFT_HIP and b == RIGHT_HIP) else (80, 240, 180)
            cv2.line(canvas_rgb, p1, p2, line_color, 2, cv2.LINE_AA)

        # Eje visual de columna y centro de cadera para notar balanceo y giro al instante.
        sh_x = 0.5 * (float(frame.pose_image[LEFT_SHOULDER, 0]) + float(frame.pose_image[RIGHT_SHOULDER, 0]))
        sh_y = 0.5 * (float(frame.pose_image[LEFT_SHOULDER, 1]) + float(frame.pose_image[RIGHT_SHOULDER, 1]))
        hip_x, hip_y = frame.posture.hip_center_xy
        cv2.line(
            canvas_rgb,
            (int(sh_x * w), int(sh_y * h)),
            (int(hip_x * w), int(hip_y * h)),
            (255, 180, 60),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(canvas_rgb, (int(hip_x * w), int(hip_y * h)), 6, (255, 175, 40), -1, cv2.LINE_AA)

        for idx in range(33):
            vis = float(frame.pose_visibility[idx])
            min_vis = 0.18 if idx in (LEFT_HIP, RIGHT_HIP) else 0.35
            if vis < min_vis:
                continue
            cx = int(frame.pose_image[idx, 0] * w)
            cy = int(frame.pose_image[idx, 1] * h)
            color = (255, 220, 70) if idx >= 23 else (90, 200, 255)
            cv2.circle(canvas_rgb, (cx, cy), 4, color, -1, cv2.LINE_AA)

    if frame.left_hand_detected:
        _draw_hand_skeleton(canvas_rgb, frame.left_hand_image, (100, 230, 255))
    if frame.right_hand_detected:
        _draw_hand_skeleton(canvas_rgb, frame.right_hand_image, (255, 140, 210))
    if frame.face_detected:
        _draw_face_contours(canvas_rgb, frame.face_image)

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

    torso_yaw = frame.posture.body_yaw_deg - yaw_offset_deg
    head_angles = (
        frame.head_euler_deg - head_offset_deg
        if head_offset_deg is not None
        else frame.head_euler_deg
    )
    hip_dx = frame.posture.hip_center_xy[0] - hip_offset_xy[0]

    cv2.rectangle(canvas_rgb, (8, 8), (485, 200), (15, 18, 24), -1)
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
        f"FPS: {fps:5.1f} | RAM: {rss_mb:5.1f} MB | TorsoYaw: {torso_yaw:+5.1f} deg",
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (230, 235, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_rgb,
        f"Cadera: Sway={frame.posture.hip_sway:+.2f} dX={hip_dx:+.2f} Roll={frame.posture.hip_roll_deg:+4.0f} Twist={frame.posture.torso_twist_deg:+4.0f}",
        (16, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 210, 110),
        1,
        cv2.LINE_AA,
    )
    lh_txt = f"{frame.left_hand_openness:.1f}" if frame.left_hand_detected else "--"
    rh_txt = f"{frame.right_hand_openness:.1f}" if frame.right_hand_detected else "--"
    cv2.putText(
        canvas_rgb,
        f"Manos: IZQ[{lh_txt}] DER[{rh_txt}] | Cabeza P/Y/R: {head_angles[0]:+4.0f}/{head_angles[1]:+4.0f}/{head_angles[2]:+4.0f}",
        (16, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (170, 245, 220),
        1,
        cv2.LINE_AA,
    )
    bs = frame.face_blendshapes
    vis_jaw = bs.get("jawOpen", 0.0)
    funnel = bs.get("mouthFunnel", 0.0)
    pucker = bs.get("mouthPucker", 0.0)
    mic_str = f"{frame.mic_mouth_open:.2f}" if mic_active else "OFF"
    cv2.putText(
        canvas_rgb,
        f"Boca: Vis={vis_jaw:.2f} Mic={mic_str} Efec={frame.mouth_open_effective:.2f} O={funnel:.2f} U={pucker:.2f}",
        (16, 126),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 175, 180),
        1,
        cv2.LINE_AA,
    )
    # Barra visual de apertura de boca efectiva (lip-sync)
    bar_w = int(120 * frame.mouth_open_effective)
    cv2.rectangle(canvas_rgb, (16, 134), (136, 142), (45, 50, 60), -1)
    if bar_w > 0:
        cv2.rectangle(canvas_rgb, (16, 134), (16 + bar_w, 142), (255, 130, 145), -1)

    blink_l = bs.get("eyeBlinkLeft", 0.0)
    blink_r = bs.get("eyeBlinkRight", 0.0)
    brow_up = bs.get("browInnerUp", 0.0)
    gx, gy = frame.gaze_xy
    cv2.putText(
        canvas_rgb,
        f"Ojos: {blink_l:.2f}/{blink_r:.2f} Mirada=({gx:+.1f},{gy:+.1f}) Cejas={brow_up:.2f}",
        (16, 162),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_rgb,
        "[C] Calibrar centro   [Q/ESC] Salir",
        (16, 186),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (150, 160, 175),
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

    def calibrate_pressed(self) -> bool:
        return glfw.get_key(self._window, glfw.KEY_C) == glfw.PRESS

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
    enable_mic: bool = True,
    mic_device: int | str | None = None,
    mic_gain: float = 1.0,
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
    yaw_offset_deg = 0.0
    head_offset_deg = np.zeros((3,), dtype=np.float32)
    hip_offset_xy = (0.5, 0.5)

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
                        if result.pose_detected:
                            yaw_offset_deg = result.posture.body_yaw_deg
                            hip_offset_xy = result.posture.hip_center_xy
                        if result.face_detected:
                            np.copyto(head_offset_deg, result.head_euler_deg)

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
                        draw_tracking_overlay(
                            overlay_buf,
                            result,
                            fps_ema,
                            rss_mb,
                            yaw_offset_deg=yaw_offset_deg,
                            head_offset_deg=head_offset_deg,
                            hip_offset_xy=hip_offset_xy,
                            mic_active=mic_active,
                        )
                        window.render_rgb(overlay_buf)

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
            finally:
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
