"""Detección One-Shot de presencia y posición de la boca en la vista frontal.

Combina MediaPipe FaceLandmarker (modo IMAGE, usando el mismo `face_landmarker.task` local),
respaldo por proporciones del rostro y verificación visual local (contraste labial, bordes
horizontales y filtro anti-mascarilla) para distinguir con fiabilidad personajes con boca real
de personajes con mascarilla, casco o sin boca.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.pose_points import MIN_CONFIDENCE
from curituber.core.topology import NOSE

# Índices de contorno labial en MediaPipe FaceLandmarker (478 puntos).
_MP_MOUTH = (61, 291, 13, 14, 0, 17, 78, 308, 82, 312, 87, 317)


@dataclass(frozen=True)
class FacialFeatureBox:
    """Estado y geometría normalizada [0..1] de un rasgo facial en el recorte frontal."""

    present: bool
    center_uv: tuple[float, float]
    radius_uv: tuple[float, float]
    confidence: float
    source: str  # "manual" | "mediapipe" | "visual" | "absent"

    def to_dict(self) -> dict[str, object]:
        return {
            "present": bool(self.present),
            "center": [round(float(self.center_uv[0]), 5), round(float(self.center_uv[1]), 5)],
            "radius": [round(float(self.radius_uv[0]), 5), round(float(self.radius_uv[1]), 5)],
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
        }


@dataclass(frozen=True)
class DetectedFaceFeatures:
    """Presencia, ubicación y tono de cavidad de la boca detectada en la referencia frontal."""

    mouth: FacialFeatureBox
    cavity_rgb: tuple[float, float, float] = (0.16, 0.05, 0.06)

    @property
    def has_mouth(self) -> bool:
        return self.mouth.present

    def to_metadata(self, layout: CharacterLayout | None = None) -> dict[str, object]:
        entry = self.mouth.to_dict()
        if layout is not None:
            cx, cy = layout.to_world_xy(*self.mouth.center_uv)
            rx = self.mouth.radius_uv[0] * layout.aspect_w_over_h * layout.meter_per_norm_y
            ry = self.mouth.radius_uv[1] * layout.meter_per_norm_y
            entry["box_m"] = [round(cx, 5), round(cy, 5), round(rx, 5), round(ry, 5)]

        meta: dict[str, object] = {
            "mouth": entry,
            "cavity_rgb": [round(c, 4) for c in self.cavity_rgb],
        }
        if layout is not None:
            meta["chin_y_m"] = round(layout.to_world_xy(0.0, layout.chin_y)[1], 5)
        return meta

    def apply_to_layout(self, layout: CharacterLayout) -> CharacterLayout:
        """Afina la altura de la boca en `CharacterLayout` con lo detectado."""
        return replace(
            layout,
            mouth_y=self.mouth.center_uv[1] if self.mouth.present else layout.mouth_y,
        )


def _head_crop_box(layout: CharacterLayout, h: int, w: int) -> tuple[int, int, int, int]:
    """Caja en píxeles `(x0, y0, x1, y1)` centrada en la cabeza con margen suave."""
    head_h = max(0.06, layout.chin_y - layout.head_top_y)
    sh_span = max(0.08, abs(layout.sh_l[0] - layout.sh_r[0]))
    cx = layout.nose_xy[0]
    cy = 0.5 * (layout.head_top_y + layout.chin_y)
    half_y = 0.68 * head_h
    half_x = max(0.55 * sh_span, half_y / max(0.3, layout.aspect_w_over_h))
    x0 = max(0, int(round((cx - half_x) * w)))
    x1 = min(w, int(round((cx + half_x) * w)))
    y0 = max(0, int(round((cy - half_y) * h)))
    y1 = min(h, int(round((cy + half_y) * h)))
    return x0, y0, max(x0 + 8, x1), max(y0 + 8, y1)


def _mp_box(
    lms: list, indices: tuple[int, ...], crop: tuple[int, int, int, int], w: int, h: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    x0, y0, x1, y1 = crop
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    us = [(x0 + float(lms[i].x) * cw) / max(1, w) for i in indices]
    vs = [(y0 + float(lms[i].y) * ch) / max(1, h) for i in indices]
    cx, cy = 0.5 * (min(us) + max(us)), 0.5 * (min(vs) + max(vs))
    rx = max(0.009, 0.55 * (max(us) - min(us)))
    ry = max(0.006, 0.65 * (max(vs) - min(vs)))
    return (float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0))), (rx, ry)


def _run_mediapipe_mouth(
    rgb: np.ndarray,
    alpha: np.ndarray,
    layout: CharacterLayout,
    face_model_path: Path | None,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Ejecuta MediaPipe FaceLandmarker en modo IMAGE sobre el recorte de cabeza."""
    if face_model_path is None or not face_model_path.is_file():
        return None
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = _head_crop_box(layout, h, w)
    crop_rgb = rgb[y0:y1, x0:x1]
    if crop_rgb.size == 0:
        return None

    ch, cw = crop_rgb.shape[:2]
    scale = max(1.0, 256.0 / max(1, min(ch, cw)))
    if scale > 1.05:
        img_in = cv2.resize(
            crop_rgb,
            (int(round(cw * scale)), int(round(ch * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        img_in = np.ascontiguousarray(crop_rgb)

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
    )
    with mp_vision.FaceLandmarker.create_from_options(opts) as detector:
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_in))

    if not res.face_landmarks or len(res.face_landmarks[0]) < 400:
        return None
    mouth = _mp_box(res.face_landmarks[0], _MP_MOUTH, (x0, y0, x1, y1), w, h)
    cx, cy = mouth[0]
    px = int(np.clip(round(cx * (w - 1)), 0, w - 1))
    py = int(np.clip(round(cy * (h - 1)), 0, h - 1))
    if float(alpha[py, px]) < 0.35:
        return None
    return mouth


def _patch_bounds(
    center_uv: tuple[float, float], radius_uv: tuple[float, float], h: int, w: int
) -> tuple[int, int, int, int]:
    cx, cy = center_uv[0] * w, center_uv[1] * h
    rx, ry = max(3.0, radius_uv[0] * w), max(3.0, radius_uv[1] * h)
    x0 = max(0, int(round(cx - rx)))
    x1 = min(w, max(x0 + 3, int(round(cx + rx))))
    y0 = max(0, int(round(cy - ry)))
    y1 = min(h, max(y0 + 3, int(round(cy + ry))))
    return x0, y0, x1, y1


def _verify_mouth_patch(
    rgb: np.ndarray,
    alpha: np.ndarray,
    center_uv: tuple[float, float],
    radius_uv: tuple[float, float],
    *,
    prior_boost: float = 0.0,
) -> tuple[bool, float, tuple[float, float]]:
    """Comprueba evidencia visual real de boca y refina su altura `v` al borde labial."""
    h, w = alpha.shape
    search_r = (radius_uv[0] * 1.15, radius_uv[1] * 1.45)
    x0, y0, x1, y1 = _patch_bounds(center_uv, search_r, h, w)
    a_patch = alpha[y0:y1, x0:x1]
    if a_patch.size < 9 or float(np.mean(a_patch >= 0.45)) < 0.70:
        return False, 0.0, center_uv

    rgb_f = rgb[y0:y1, x0:x1].astype(np.float32)
    fg = a_patch >= 0.45
    gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    ph = gray.shape[0]
    band_top = rgb_f[: max(1, ph // 4)]
    band_bot = rgb_f[min(ph - 1, (3 * ph) // 4) :]
    surround = np.concatenate([band_top.reshape(-1, 3), band_bot.reshape(-1, 3)], axis=0)
    skin_ref = np.median(surround, axis=0)

    mid_y0, mid_y1 = max(0, ph // 5), min(ph, max(ph // 5 + 2, (4 * ph) // 5))
    mid_rgb = rgb_f[mid_y0:mid_y1]
    mid_gray = gray[mid_y0:mid_y1]
    mid_fg = fg[mid_y0:mid_y1]
    if not np.any(mid_fg):
        return False, 0.0, center_uv

    color_deltas = np.linalg.norm(mid_rgb[mid_fg] - skin_ref[None, :], axis=1)
    peak_delta = float(np.percentile(color_deltas, 96))
    lum_range = float(np.percentile(mid_gray[mid_fg], 96) - np.percentile(mid_gray[mid_fg], 4))

    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    mid_gy = gy[mid_y0:mid_y1]
    mid_gx = gx[mid_y0:mid_y1]
    horiz_p90 = float(np.percentile(mid_gy[mid_fg], 95))
    row_energy = np.mean(np.where(mid_fg, mid_gy, 0.0), axis=1)
    best_row = int(np.argmax(row_energy)) if len(row_energy) else 0
    refined_v = float(np.clip((y0 + mid_y0 + best_row + 0.5) / max(1, h), 0.0, 1.0))

    if lum_range < 16.0 and peak_delta < 18.0 and horiz_p90 < 24.0:
        return False, 0.05, center_uv

    vert_ratio = float(np.mean(mid_gx[mid_fg])) / max(1.0, float(np.mean(mid_gy[mid_fg])))
    horiz_bonus = 1.0 if vert_ratio <= 1.35 else 0.55

    score_col = float(np.clip((peak_delta - 15.0) / 42.0, 0.0, 1.0))
    score_lum = float(np.clip((lum_range - 15.0) / 45.0, 0.0, 1.0))
    score_edge = float(np.clip((horiz_p90 - 20.0) / 75.0, 0.0, 1.0)) * horiz_bonus
    visual_conf = 0.45 * max(score_col, score_lum) + 0.35 * score_edge + 0.20 * score_col
    conf = float(
        np.clip(visual_conf + prior_boost * (0.20 if visual_conf > 0.16 else 0.0), 0.0, 1.0)
    )
    return conf >= 0.28, conf, (center_uv[0], refined_v)


def _fallback_mouth(
    layout: CharacterLayout, pose_keypoints: np.ndarray | None
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Propone la caja de boca desde proporciones del rostro."""
    head_h = max(0.05, layout.chin_y - layout.head_top_y)
    mouth_rx = max(0.016, 0.42 * abs(layout.eye_l_xy[0] - layout.eye_r_xy[0]))
    mouth_ry = max(0.009, 0.11 * head_h)
    has_pose_n = pose_keypoints is not None and float(pose_keypoints[NOSE, 2]) >= MIN_CONFIDENCE
    nose_y = layout.nose_xy[1]
    mouth_cy = float(
        np.clip(nose_y + 0.44 * max(0.015, layout.chin_y - nose_y), nose_y, layout.chin_y)
    )
    mouth_cx = 0.5 * (layout.eye_l_xy[0] + layout.eye_r_xy[0])
    return (mouth_cx, mouth_cy), (mouth_rx, mouth_ry), (0.20 if has_pose_n else 0.0)


def _sample_cavity_rgb(
    rgb: np.ndarray,
    alpha: np.ndarray,
    mouth: FacialFeatureBox,
) -> tuple[float, float, float]:
    """Muestrea tono interior oscuro armonizado con la zona labial del personaje."""
    cavity_rgb = (0.18, 0.06, 0.07)
    if mouth.present:
        h, w = alpha.shape
        x0, y0, x1, y1 = _patch_bounds(mouth.center_uv, mouth.radius_uv, h, w)
        fg = alpha[y0:y1, x0:x1] >= 0.5
        if np.any(fg):
            dark = np.percentile(rgb[y0:y1, x0:x1][fg].astype(np.float32), 12, axis=0) / 255.0
            cavity_rgb = (
                float(np.clip(0.55 * dark[0] + 0.45 * cavity_rgb[0], 0.05, 0.28)),
                float(np.clip(0.55 * dark[1] + 0.45 * cavity_rgb[1], 0.02, 0.12)),
                float(np.clip(0.55 * dark[2] + 0.45 * cavity_rgb[2], 0.02, 0.14)),
            )
    return cavity_rgb


def detect_face_features(
    rgb: np.ndarray,
    alpha: np.ndarray,
    layout: CharacterLayout,
    *,
    pose_keypoints: np.ndarray | None = None,
    face_model_path: Path | None = None,
    manual_face: dict[str, tuple[float, float] | None] | None = None,
) -> DetectedFaceFeatures:
    """Detecta si el personaje tiene boca real y calcula su posición, tamaño y cavidad."""
    mp_mouth = _run_mediapipe_mouth(rgb, alpha, layout, face_model_path)
    if mp_mouth is not None:
        mo_c, mo_r = mp_mouth
        mo_boost, mo_src = 0.70, "mediapipe"
    else:
        mo_c, mo_r, mo_boost = _fallback_mouth(layout, pose_keypoints)
        mo_src = "visual"

    manual = manual_face or {}
    if "mouth" in manual:
        pt = manual["mouth"]
        if pt is None:
            mouth_box = FacialFeatureBox(False, mo_c, mo_r, 0.0, "manual")
        else:
            mouth_box = FacialFeatureBox(True, pt, mo_r, 1.0, "manual")
    else:
        ok, conf, ref_c = _verify_mouth_patch(rgb, alpha, mo_c, mo_r, prior_boost=mo_boost)
        final_c = mo_c if mo_src == "mediapipe" else ref_c
        mouth_box = FacialFeatureBox(ok, final_c, mo_r, conf, mo_src if ok else "absent")

    return DetectedFaceFeatures(
        mouth=mouth_box,
        cavity_rgb=_sample_cavity_rgb(rgb, alpha, mouth_box),
    )
