"""Síntesis ligera de textura trasera/nuca y atlas UV doble cara sin difusión."""

from __future__ import annotations

import cv2
import numpy as np

from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.matting import decontaminate_edges
from curituber.avatar.parts import ARMS, BodyParts


def _sample_head_back_color(
    rgb: np.ndarray,
    alpha: np.ndarray,
    layout: CharacterLayout,
) -> tuple[np.ndarray, np.ndarray]:
    """Estima color de cabello/corona y color de piel/nuca a partir de la silueta."""
    h, w = alpha.shape
    fg = alpha >= 0.45
    head_h = max(0.05, layout.neck_y - layout.head_top_y)

    # Zona alta de corona/pelo y laterales de sien
    y0 = max(0, int((layout.head_top_y + 0.04 * head_h) * h))
    y1 = max(y0 + 2, int((layout.head_top_y + 0.36 * head_h) * h))
    cx = int(np.clip(layout.nose_xy[0] * w, 0, w - 1))
    rx = max(6, int(abs(layout.eye_l_xy[0] - layout.eye_r_xy[0]) * 1.9 * w))
    x0, x1 = max(0, cx - rx), min(w, cx + rx)

    crown_mask = fg[y0:y1, x0:x1]
    if np.any(crown_mask):
        hair_col = np.median(rgb[y0:y1, x0:x1][crown_mask], axis=0).astype(np.float32)
    else:
        ny0 = max(0, int(layout.head_top_y * h))
        ny1 = min(h, int(layout.neck_y * h))
        head_fg = fg[ny0:ny1, :]
        hair_col = (
            np.median(rgb[ny0:ny1][head_fg], axis=0).astype(np.float32)
            if np.any(head_fg)
            else np.array([60.0, 50.0, 48.0], dtype=np.float32)
        )

    # Piel/nuca desde zona de mejillas/barbilla/cuello
    ny_a = max(0, int((layout.mouth_y - 0.08 * head_h) * h))
    ny_b = min(h, int((layout.neck_y + 0.03) * h))
    nrx = max(4, int(abs(layout.eye_l_xy[0] - layout.eye_r_xy[0]) * 0.9 * w))
    neck_mask = fg[ny_a:ny_b, max(0, cx - nrx) : min(w, cx + nrx)]
    if np.any(neck_mask):
        neck_patch = rgb[ny_a:ny_b, max(0, cx - nrx) : min(w, cx + nrx)][neck_mask]
        nape_col = np.median(neck_patch, axis=0).astype(np.float32)
    else:
        nape_col = np.clip(hair_col * 0.88 + 20.0, 0.0, 255.0)
    return hair_col, nape_col


def erase_arms_from_torso(
    rgba: np.ndarray,
    alpha: np.ndarray,
    arms: np.ndarray,
    hidden: np.ndarray,
) -> np.ndarray:
    """Pinta el torso que un brazo tapaba en la imagen, a partir de la ropa que lo rodea."""
    h, w = alpha.shape
    # A media resolución: es una zona difusa y así cuesta una cuarta parte.
    size = (max(1, w // 2), max(1, h // 2))
    target = cv2.resize(hidden.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    unknown = cv2.resize(arms.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    unknown |= cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) < 0.5
    grow = np.ones((7, 7), dtype=np.uint8)
    unknown = cv2.dilate(unknown.astype(np.uint8), grow)
    if not target.any() or unknown.all():
        return rgba

    ys, xs = np.where(target)
    pad = max(8, size[1] // 16)
    box = np.s_[max(0, ys.min() - pad) : ys.max() + pad, max(0, xs.min() - pad) : xs.max() + pad]
    small = cv2.resize(rgba[:, :, :3], size, interpolation=cv2.INTER_AREA)
    small[box] = cv2.inpaint(small[box].copy(), unknown[box], 5, cv2.INPAINT_TELEA)

    paint = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.dilate(cv2.resize(target.astype(np.uint8), (w, h)), grow).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 2.0)[:, :, None]
    out = rgba.copy()
    out[:, :, :3] = (rgba[:, :, :3] * (1.0 - mask) + paint * mask).astype(np.uint8)
    return out


def synthesize_back_rgba(
    rgba: np.ndarray,
    alpha: np.ndarray,
    layout: CharacterLayout,
) -> np.ndarray:
    """Genera textura trasera coherente con nuca/cabello cubriendo rasgos faciales y pecho."""
    h, w = alpha.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    fg = alpha >= 0.30
    back = rgb.copy()

    hair_col, nape_col = _sample_head_back_color(rgba[:, :, :3], alpha, layout)
    yy, xx = np.mgrid[0:h, 0:w]
    yn = yy.astype(np.float32) / float(max(1, h - 1))
    xn = xx.astype(np.float32) / float(max(1, w - 1))

    # 1. Cubrir cara con cabello/corona + degradado suave hacia nuca
    head_h = max(0.05, layout.neck_y - layout.head_top_y)
    face_cx = 0.5 * (layout.eye_l_xy[0] + layout.eye_r_xy[0])
    face_cy = 0.5 * (0.5 * (layout.eye_l_xy[1] + layout.eye_r_xy[1]) + layout.mouth_y)
    eye_span = max(0.03, abs(layout.eye_l_xy[0] - layout.eye_r_xy[0]))
    face_rx = max(eye_span * 1.45, abs(layout.sh_l[0] - layout.sh_r[0]) * 0.36)
    face_ry = max(head_h * 0.34, abs(layout.mouth_y - layout.eye_l_xy[1]) * 1.45)

    d2_face = ((xn - face_cx) / max(1e-4, face_rx)) ** 2 + (
        (yn - face_cy) / max(1e-4, face_ry)
    ) ** 2
    # Excluir parte más baja de la barbilla/cuello para transicionar limpiamente a nuca
    face_w = np.clip(1.0 - np.clip((d2_face - 0.55) / 0.55, 0.0, 1.0), 0.0, 1.0)
    face_w = cv2.GaussianBlur(face_w.astype(np.float32), (0, 0), sigmaX=max(2.0, w * 0.01))
    face_w = np.where(fg, face_w, 0.0)

    # Textura sutil de mechones/sombreado vertical en la parte trasera de la cabeza
    strand_wave = (
        0.92
        + 0.05 * np.sin(xn * (w * 0.35))
        + 0.03 * np.cos(yn * (h * 0.08) + xn * (w * 0.14))
    )
    drop = np.clip((yn - layout.head_top_y) / head_h, 0.0, 1.0)
    depth_shade = np.clip(0.95 - 0.12 * drop, 0.80, 1.0)
    hair_fill = np.clip(
        hair_col[None, None, :] * (strand_wave * depth_shade)[:, :, None], 0.0, 255.0
    )
    back = back * (1.0 - face_w[:, :, None]) + hair_fill * face_w[:, :, None]

    # Nuca: entre la base trasera del cráneo y el cuello
    nape_y0 = layout.head_top_y + 0.72 * head_h
    nape_y1 = min(layout.bottom_y, layout.neck_y + 0.025)
    nape_rx = max(0.025, face_rx * 0.55)
    nape_mask = (
        fg
        & (yn >= nape_y0)
        & (yn <= nape_y1)
        & (np.abs(xn - layout.center_x) <= nape_rx)
    ).astype(np.float32)
    if np.any(nape_mask > 0.1):
        nape_w = cv2.GaussianBlur(nape_mask, (0, 0), sigmaX=max(2.0, w * 0.008)) * 0.82
        nape_fill = np.clip(nape_col[None, None, :] * 0.90, 0.0, 255.0)
        back = back * (1.0 - nape_w[:, :, None]) + nape_fill * nape_w[:, :, None]

    # 2. Suavizar zona central del cuello/pecho (escote/corbata/estampado frontal) en la espalda
    sh_span = max(0.08, abs(layout.sh_l[0] - layout.sh_r[0]))
    chest_y0 = layout.neck_y + 0.01
    chest_y1 = layout.neck_y + 0.45 * max(0.06, layout.hip_y - layout.neck_y)
    emblem_mask = (
        fg
        & (yn >= chest_y0)
        & (yn <= chest_y1)
        & (np.abs(xn - layout.center_x) <= sh_span * 0.36)
    ).astype(np.uint8)
    if np.any(emblem_mask):
        # Tomar el color dominante de las bandas laterales de la camisa para mantener espalda limpia
        inpainted = cv2.inpaint(
            np.clip(back, 0.0, 255.0).astype(np.uint8),
            emblem_mask * 255,
            inpaintRadius=max(4, int(w * 0.03)),
            flags=cv2.INPAINT_TELEA,
        ).astype(np.float32)
        sigma = max(2.0, w * 0.01)
        chest_w = cv2.GaussianBlur(emblem_mask.astype(np.float32), (0, 0), sigmaX=sigma)
        back = back * (1.0 - chest_w[:, :, None]) + inpainted * chest_w[:, :, None]

    # Ligero sombreado ambiental en espalda para lectura 3D al girar 360°
    body_shade = 0.92 - 0.04 * np.clip(np.abs(xn - layout.center_x) / max(0.1, sh_span), 0.0, 1.0)
    back = np.clip(back * body_shade[:, :, None], 0.0, 255.0).astype(np.uint8)
    back = decontaminate_edges(back, alpha, iters=6)
    return np.dstack([back, rgba[:, :, 3]])


def build_dual_texture_atlas(
    front_rgba: np.ndarray,
    alpha: np.ndarray,
    layout: CharacterLayout,
    *,
    parts: BodyParts | None = None,
) -> np.ndarray:
    """Construye atlas [Frente (u 0..0.5) | Espalda/Nuca (u 0.5..1.0)] en RGBA."""
    source = front_rgba
    if parts is not None:
        arms = np.isin(parts.labels, ARMS)
        source = erase_arms_from_torso(front_rgba, alpha, arms, parts.behind_arms)
    back_rgba = synthesize_back_rgba(source, alpha, layout)
    # Hornear fondo ligeramente extendido y alpha opaco (255) para sellar la costura frente/espalda.
    front_rgb = decontaminate_edges(front_rgba[:, :, :3], alpha, iters=8)
    opaque = np.full(alpha.shape, 255, dtype=np.uint8)
    clean_front = np.dstack([front_rgb, opaque])
    clean_back = np.dstack([back_rgba[:, :, :3], opaque])
    return np.concatenate([clean_front, clean_back], axis=1)
