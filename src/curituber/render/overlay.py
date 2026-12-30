"""Overlay de diagnóstico 2D para validar tracking y telemetría (Hito 1)."""

from __future__ import annotations

import cv2
import numpy as np

from curituber.core.topology import (
    FACE_EYE_CONNECTIONS,
    FACE_EYEBROW_CONNECTIONS,
    FACE_IRIS_CONNECTIONS,
    FACE_LIPS_CONNECTIONS,
    FACE_OVAL_CONNECTIONS,
    HAND_CONNECTIONS,
    HAND_LANDMARK_COUNT,
    LEFT_HIP,
    LEFT_SHOULDER,
    POSE_CONNECTIONS,
    POSE_LANDMARK_COUNT,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)
from curituber.core.types import CalibrationState, PostureMode, TrackingFrame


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
    for j in range(HAND_LANDMARK_COUNT):
        cx = int(hand_image[j, 0] * w)
        cy = int(hand_image[j, 1] * h)
        cv2.circle(canvas_rgb, (cx, cy), 3, color, -1, cv2.LINE_AA)


def _draw_face_contours(canvas_rgb: np.ndarray, face_image: np.ndarray) -> None:
    _draw_connections(canvas_rgb, face_image, FACE_OVAL_CONNECTIONS, (95, 135, 145), thickness=1)
    _draw_connections(
        canvas_rgb, face_image, FACE_EYEBROW_CONNECTIONS, (120, 230, 255), thickness=1
    )
    _draw_connections(canvas_rgb, face_image, FACE_EYE_CONNECTIONS, (110, 195, 255), thickness=1)
    _draw_connections(canvas_rgb, face_image, FACE_IRIS_CONNECTIONS, (255, 235, 80), thickness=1)
    _draw_connections(canvas_rgb, face_image, FACE_LIPS_CONNECTIONS, (255, 130, 140), thickness=2)


def _draw_pose_skeleton(canvas_rgb: np.ndarray, frame: TrackingFrame) -> None:
    h, w = canvas_rgb.shape[:2]
    for a, b in POSE_CONNECTIONS:
        min_vis = 0.18 if (a in (LEFT_HIP, RIGHT_HIP) or b in (LEFT_HIP, RIGHT_HIP)) else 0.35
        if frame.pose_visibility[a] < min_vis or frame.pose_visibility[b] < min_vis:
            continue
        p1 = (int(frame.pose_image[a, 0] * w), int(frame.pose_image[a, 1] * h))
        p2 = (int(frame.pose_image[b, 0] * w), int(frame.pose_image[b, 1] * h))
        line_color = (255, 195, 70) if (a == LEFT_HIP and b == RIGHT_HIP) else (80, 240, 180)
        cv2.line(canvas_rgb, p1, p2, line_color, 2, cv2.LINE_AA)

    sh_x = 0.5 * (
        float(frame.pose_image[LEFT_SHOULDER, 0]) + float(frame.pose_image[RIGHT_SHOULDER, 0])
    )
    sh_y = 0.5 * (
        float(frame.pose_image[LEFT_SHOULDER, 1]) + float(frame.pose_image[RIGHT_SHOULDER, 1])
    )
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

    for idx in range(POSE_LANDMARK_COUNT):
        min_vis = 0.18 if idx in (LEFT_HIP, RIGHT_HIP) else 0.35
        if float(frame.pose_visibility[idx]) < min_vis:
            continue
        cx = int(frame.pose_image[idx, 0] * w)
        cy = int(frame.pose_image[idx, 1] * h)
        color = (255, 220, 70) if idx >= LEFT_HIP else (90, 200, 255)
        cv2.circle(canvas_rgb, (cx, cy), 4, color, -1, cv2.LINE_AA)


def _draw_hud(
    canvas_rgb: np.ndarray,
    frame: TrackingFrame,
    fps: float,
    rss_mb: float,
    calibration: CalibrationState,
    mic_active: bool,
) -> None:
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

    torso_yaw = frame.posture.body_yaw_deg - calibration.yaw_offset_deg
    head_angles = (
        frame.head_euler_deg - calibration.head_offset_deg
        if calibration.head_offset_deg is not None
        else frame.head_euler_deg
    )
    hip_dx = frame.posture.hip_center_xy[0] - calibration.hip_offset_x

    cv2.rectangle(canvas_rgb, (8, 8), (485, 238), (15, 18, 24), -1)
    cv2.putText(
        canvas_rgb, mode_label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, mode_color, 1, cv2.LINE_AA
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
        f"Cadera: Sway={frame.posture.hip_sway:+.2f} dX={hip_dx:+.2f} "
        f"Roll={frame.posture.hip_roll_deg:+4.0f} Twist={frame.posture.torso_twist_deg:+4.0f}",
        (16, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 210, 110),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_rgb,
        f"Hombros: IZQ={frame.posture.left_shoulder_elev_deg:+4.0f} "
        f"DER={frame.posture.right_shoulder_elev_deg:+4.0f}",
        (16, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (130, 235, 255),
        1,
        cv2.LINE_AA,
    )
    lh_txt = f"{frame.left_hand_openness:.1f}" if frame.left_hand_detected else "--"
    rh_txt = f"{frame.right_hand_openness:.1f}" if frame.right_hand_detected else "--"
    cv2.putText(
        canvas_rgb,
        f"Manos: IZQ[{lh_txt}] DER[{rh_txt}] | Cabeza P/Y/R: "
        f"{head_angles[0]:+4.0f}/{head_angles[1]:+4.0f}/{head_angles[2]:+4.0f}",
        (16, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (170, 245, 220),
        1,
        cv2.LINE_AA,
    )

    bs = frame.face_blendshapes
    mic_str = f"{frame.mic_mouth_open:.2f}" if mic_active else "OFF"
    occ_tag = (
        " [MIC-ONLY]" if frame.hand_over_mouth else (" [HOLD]" if frame.hand_over_face else "")
    )
    cv2.putText(
        canvas_rgb,
        f"Boca: Cara={frame.face_mouth_open:.2f} Mic={mic_str} "
        f"Efec={frame.mouth_open_effective:.2f}{occ_tag}",
        (16, 146),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 175, 180),
        1,
        cv2.LINE_AA,
    )

    bar_w = int(120 * frame.mouth_open_effective)
    cv2.rectangle(canvas_rgb, (16, 154), (136, 162), (45, 50, 60), -1)
    if bar_w > 0:
        cv2.rectangle(canvas_rgb, (16, 154), (16 + bar_w, 162), (255, 130, 145), -1)

    # Gestos crudos de MediaPipe (sin la cara neutra de la calibración) para afinar umbrales.
    pucker = max(bs.get("mouthPucker", 0.0), bs.get("mouthFunnel", 0.0))
    stretch = 0.5 * (bs.get("mouthStretchLeft", 0.0) + bs.get("mouthStretchRight", 0.0))
    frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
    side = bs.get("mouthLeft", 0.0) - bs.get("mouthRight", 0.0)
    smile_l, smile_r = bs.get("mouthSmileLeft", 0.0), bs.get("mouthSmileRight", 0.0)
    cv2.putText(
        canvas_rgb,
        f"Gestos: Sonr={smile_l:.2f}/{smile_r:.2f} "
        f"Morro={pucker:.2f} Estir={stretch:.2f} Triste={frown:.2f} Lado={side:+.2f}",
        (16, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 205, 170),
        1,
        cv2.LINE_AA,
    )

    blink_l = bs.get("eyeBlinkLeft", 0.0)
    blink_r = bs.get("eyeBlinkRight", 0.0)
    brow_up = bs.get("browInnerUp", 0.0)
    gx, gy = frame.gaze_xy
    cv2.putText(
        canvas_rgb,
        f"Ojos: {blink_l:.2f}/{blink_r:.2f} Mirada=({gx:+.1f},{gy:+.1f}) Cejas={brow_up:.2f}",
        (16, 204),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_rgb,
        "[C] Calibrar centro y cara seria   [Q/ESC] Salir",
        (16, 228),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (150, 160, 175),
        1,
        cv2.LINE_AA,
    )


def draw_tracking_overlay(
    canvas_rgb: np.ndarray,
    frame: TrackingFrame,
    fps: float,
    rss_mb: float,
    calibration: CalibrationState | None = None,
    mic_active: bool = False,
) -> None:
    """Dibuja esqueleto, cadera, manos, cara, lip-sync y telemetría sobre un buffer RGB."""
    if frame.pose_detected:
        _draw_pose_skeleton(canvas_rgb, frame)
    if frame.left_hand_detected:
        _draw_hand_skeleton(canvas_rgb, frame.left_hand_image, (100, 230, 255))
    if frame.right_hand_detected:
        _draw_hand_skeleton(canvas_rgb, frame.right_hand_image, (255, 140, 210))
    if frame.face_detected:
        _draw_face_contours(canvas_rgb, frame.face_image)

    _draw_hud(
        canvas_rgb,
        frame,
        fps,
        rss_mb,
        calibration or CalibrationState(),
        mic_active,
    )
