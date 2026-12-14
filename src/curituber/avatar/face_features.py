"""Detección One-Shot de ojos y boca en la vista frontal: presencia, posición y tamaño.

Combina MediaPipe FaceLandmarker (modo IMAGE, `face_landmarks.py`), respaldo por proporciones del
rostro y verificación visual local (contraste labial, bordes horizontales y filtro anti-mascarilla)
para distinguir personajes con boca real de personajes con mascarilla, casco o sin boca. Los ojos
(`face_eyes.py`) se comprueban igual para no pintar párpados sobre un visor. Lo marcado a mano en
el editor (centro y tamaño de cada recuadro) manda sobre lo detectado.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from curituber.avatar.face_box import FacialFeatureBox, patch_bounds
from curituber.avatar.face_eyes import DetectedEyes, detect_eyes
from curituber.avatar.face_landmarks import run_mediapipe_face
from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.pose_points import MIN_CONFIDENCE
from curituber.core.topology import NOSE

_NO_EYE = FacialFeatureBox(False, (0.5, 0.3), (0.02, 0.01), 0.0, "absent")


def _box_metadata(box: FacialFeatureBox, layout: CharacterLayout | None) -> dict[str, object]:
    """Recuadro para el .glb; con `layout` añade `box_m` (centro y radios en metros del avatar)."""
    entry = box.to_dict()
    if layout is not None:
        cx, cy = layout.to_world_xy(*box.center_uv)
        rx = box.radius_uv[0] * layout.aspect_w_over_h * layout.meter_per_norm_y
        ry = box.radius_uv[1] * layout.meter_per_norm_y
        entry["box_m"] = [round(cx, 5), round(cy, 5), round(rx, 5), round(ry, 5)]
    return entry


@dataclass(frozen=True)
class DetectedFaceFeatures:
    """Presencia, ubicación y colores de ojos y boca detectados en la referencia frontal."""

    mouth: FacialFeatureBox
    cavity_rgb: tuple[float, float, float] = (0.16, 0.05, 0.06)
    eyes: DetectedEyes = field(default_factory=lambda: DetectedEyes(_NO_EYE, _NO_EYE))

    @property
    def has_mouth(self) -> bool:
        return self.mouth.present

    @property
    def has_eyes(self) -> bool:
        return self.eyes.left.present or self.eyes.right.present

    def to_metadata(self, layout: CharacterLayout | None = None) -> dict[str, object]:
        meta: dict[str, object] = {
            "mouth": _box_metadata(self.mouth, layout),
            "cavity_rgb": [round(c, 4) for c in self.cavity_rgb],
            "eyes": {
                "left": _box_metadata(self.eyes.left, layout),
                "right": _box_metadata(self.eyes.right, layout),
            },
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
    x0, y0, x1, y1 = patch_bounds(center_uv, search_r, h, w)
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
        x0, y0, x1, y1 = patch_bounds(mouth.center_uv, mouth.radius_uv, h, w)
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
    manual_sizes: dict[str, tuple[float, float]] | None = None,
) -> DetectedFaceFeatures:
    """Detecta ojos y boca reales del personaje y calcula posición, tamaño y colores."""
    landmarks = run_mediapipe_face(rgb, alpha, layout, face_model_path)
    if landmarks is not None and landmarks.mouth is not None:
        mo_c, mo_r = landmarks.mouth
        mo_boost, mo_src = 0.70, "mediapipe"
    else:
        mo_c, mo_r, mo_boost = _fallback_mouth(layout, pose_keypoints)
        mo_src = "visual"

    manual = manual_face or {}
    sizes = manual_sizes or {}
    if "mouth" in manual:
        pt = manual["mouth"]
        if pt is None:
            mouth_box = FacialFeatureBox(False, mo_c, mo_r, 0.0, "manual")
        else:
            mouth_box = FacialFeatureBox(True, pt, sizes.get("mouth", mo_r), 1.0, "manual")
    else:
        ok, conf, ref_c = _verify_mouth_patch(rgb, alpha, mo_c, mo_r, prior_boost=mo_boost)
        final_c = mo_c if mo_src == "mediapipe" else ref_c
        mouth_box = FacialFeatureBox(ok, final_c, mo_r, conf, mo_src if ok else "absent")

    return DetectedFaceFeatures(
        mouth=mouth_box,
        cavity_rgb=_sample_cavity_rgb(rgb, alpha, mouth_box),
        eyes=detect_eyes(rgb, alpha, layout, landmarks, manual_face=manual, manual_sizes=sizes),
    )
