"""Iluminación local, tinte ambiental suavizado y composición RGBA con oclusiones."""

from __future__ import annotations

import cv2
import numpy as np


def estimate_local_scene_tint(
    bg_rgb: np.ndarray,
    box_norm: np.ndarray | None = None,
    *,
    tint_strength: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula `(gain_rgb, shadow_lift)` muestreando la luz local alrededor del personaje.

    Separa luminancia y crominancia con límites suaves para adaptar escenas oscuras o con luces
    de color sin saturar en exceso ni perder legibilidad estilo *curi*.
    """
    strength = float(np.clip(tint_strength, 0.0, 1.0))
    if strength <= 0.001 or bg_rgb.size == 0:
        return np.ones((3,), dtype=np.float32), np.zeros((3,), dtype=np.float32)

    h, w = bg_rgb.shape[:2]
    glob_sub = bg_rgb[:: max(1, h // 96), :: max(1, w // 96)].reshape(-1, 3).astype(np.float32)
    glob_mean = glob_sub.mean(axis=0)
    glob_p10 = np.percentile(glob_sub, 10.0, axis=0).astype(np.float32)

    scene_rgb = glob_mean
    dark_rgb = glob_p10
    if box_norm is not None and len(box_norm) >= 4:
        bx0, by0, bx1, by1 = (float(box_norm[0]), float(box_norm[1]), float(box_norm[2]), float(box_norm[3]))
        bw, bh = bx1 - bx0, by1 - by0
        if bw > 0.02 and bh > 0.02:
            pad_x = 0.35 * bw
            pad_y = 0.28 * bh
            x0 = max(0, int(round((bx0 - pad_x) * w)))
            x1 = min(w, int(round((bx1 + pad_x) * w)))
            y0 = max(0, int(round((by0 - pad_y) * h)))
            y1 = min(h, int(round((by1 + pad_y) * h)))
            if (x1 - x0) >= 8 and (y1 - y0) >= 8:
                roi = bg_rgb[y0:y1:max(1, (y1 - y0) // 48), x0:x1:max(1, (x1 - x0) // 48)]
                roi_flat = roi.reshape(-1, 3).astype(np.float32)
                loc_mean = roi_flat.mean(axis=0)
                loc_p10 = np.percentile(roi_flat, 10.0, axis=0).astype(np.float32)
                scene_rgb = 0.70 * loc_mean + 0.30 * glob_mean
                dark_rgb = 0.65 * loc_p10 + 0.35 * glob_p10

    luma = float(0.299 * scene_rgb[0] + 0.587 * scene_rgb[1] + 0.114 * scene_rgb[2])
    luma_gain = float(np.clip(luma / 132.0, 0.42, 1.18))
    chroma = np.clip(scene_rgb / max(luma, 14.0), 0.78, 1.24).astype(np.float32)

    eff_luma = (1.0 - strength) + strength * luma_gain
    chroma_s = 0.75 * strength
    eff_chroma = (1.0 - chroma_s) + chroma_s * chroma
    gain_rgb = np.clip(eff_luma * eff_chroma, 0.38, 1.30).astype(np.float32)
    shadow_lift = np.clip(dark_rgb * (0.16 * strength), 0.0, 16.0).astype(np.float32)
    return gain_rgb, shadow_lift


class TemporalTintSmoother:
    """Suavizador EMA ligero de tinte local por personaje para evitar parpadeo entre frames."""

    def __init__(self, alpha: float = 0.16) -> None:
        self._alpha = float(np.clip(alpha, 0.02, 1.0))
        self._gain: np.ndarray | None = None
        self._lift: np.ndarray | None = None

    def update(
        self,
        bg_rgb: np.ndarray,
        box_norm: np.ndarray | None = None,
        *,
        tint_strength: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray]:
        gain, lift = estimate_local_scene_tint(bg_rgb, box_norm, tint_strength=tint_strength)
        if self._gain is None or self._lift is None:
            self._gain = gain.copy()
            self._lift = lift.copy()
        else:
            a = self._alpha
            self._gain = (1.0 - a) * self._gain + a * gain
            self._lift = (1.0 - a) * self._lift + a * lift
        return self._gain, self._lift


def composite_avatar_rgba(
    bg_rgb: np.ndarray,
    avatar_rgba: np.ndarray,
    out_rgb: np.ndarray,
    *,
    tint_strength: float = 0.25,
    fg_occlusion_mask: np.ndarray | None = None,
    orig_rgb: np.ndarray | None = None,
    tint_gain: np.ndarray | None = None,
    shadow_lift: np.ndarray | None = None,
) -> np.ndarray:
    """Mezcla `avatar_rgba` sobre `bg_rgb` con tinte ambiental suave y oclusión opcional.

    - `fg_occlusion_mask`: mapa `uint8` (`0..255`, 0 = visible, 255 = tapado por primer plano).
      Se escala linealmente si su resolución es más compacta que `bg_rgb`.
    - `orig_rgb`: si se pasa junto con `fg_occlusion_mask`, restaura píxeles originales nítidos en
      las zonas de primer plano (evitando halos de dilatación de LaMa sobre objetos cercanos).
    """
    h, w = bg_rgb.shape[:2]
    alpha = avatar_rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)

    occ_f: np.ndarray | None = None
    if fg_occlusion_mask is not None:
        if fg_occlusion_mask.shape[:2] != (h, w):
            occ_rs = cv2.resize(fg_occlusion_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            occ_rs = fg_occlusion_mask
        occ_f = (occ_rs.astype(np.float32) * (1.0 / 255.0))[:, :, None]
        alpha = alpha * (1.0 - occ_f)

    fg = avatar_rgba[:, :, :3].astype(np.float32)
    if tint_gain is not None:
        fg = fg * tint_gain[None, None, :]
        if shadow_lift is not None:
            fg = fg + shadow_lift[None, None, :]
        fg = np.clip(fg, 0.0, 255.0)
    elif tint_strength > 0.001:
        gain, lift = estimate_local_scene_tint(bg_rgb, None, tint_strength=tint_strength)
        fg = np.clip(fg * gain[None, None, :] + lift[None, None, :], 0.0, 255.0)

    blended = fg * alpha + bg_rgb.astype(np.float32) * (1.0 - alpha)
    if occ_f is not None and orig_rgb is not None:
        blended = orig_rgb.astype(np.float32) * occ_f + blended * (1.0 - occ_f)

    np.copyto(out_rgb, np.clip(blended, 0.0, 255.0).astype(np.uint8))
    return out_rgb


def _nonzero_bbox(mask2d: np.ndarray) -> tuple[int, int, int, int] | None:
    """Caja `(y0, y1, x0, x1)` de los píxeles `> 0` de una matriz 2D (None si no hay ninguno)."""
    rows = np.flatnonzero(mask2d.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask2d.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def composite_avatar_rgba_inplace(
    frame_rgb: np.ndarray,
    avatar_rgba: np.ndarray,
    *,
    tint_gain: np.ndarray,
    shadow_lift: np.ndarray | None = None,
    tint_strength: float = 0.25,
    fg_occlusion_mask: np.ndarray | None = None,
    orig_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Igual que `composite_avatar_rgba(frame, avatar, frame, ...)`, pero solo en la zona afectada.

    Fuera de la caja del avatar (y de la oclusión, si se restauran píxeles originales) la mezcla
    deja el fondo exactamente igual, así que basta con operar en ese recorte: el resultado es
    idéntico byte a byte y ~10× más rápido a 1080p. Requiere el tinte ya calculado (`tint_gain`)
    porque la estimación automática de tinte mira el frame completo.
    """
    h, w = frame_rgb.shape[:2]
    occ_full: np.ndarray | None = None
    if fg_occlusion_mask is not None:
        occ_full = (
            fg_occlusion_mask
            if fg_occlusion_mask.shape[:2] == (h, w)
            else cv2.resize(fg_occlusion_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        )

    box = _nonzero_bbox(avatar_rgba[:, :, 3])
    if occ_full is not None and orig_rgb is not None:
        occ_box = _nonzero_bbox(occ_full)
        if occ_box is not None:
            box = (
                occ_box
                if box is None
                else (
                    min(box[0], occ_box[0]),
                    max(box[1], occ_box[1]),
                    min(box[2], occ_box[2]),
                    max(box[3], occ_box[3]),
                )
            )
    if box is None:
        return frame_rgb  # Ni avatar ni píxeles que restaurar: el frame no cambia.

    y0, y1, x0, x1 = box
    roi = frame_rgb[y0:y1, x0:x1]
    composite_avatar_rgba(
        roi,
        avatar_rgba[y0:y1, x0:x1],
        roi,
        tint_strength=tint_strength,
        fg_occlusion_mask=None if occ_full is None else occ_full[y0:y1, x0:x1],
        orig_rgb=None if orig_rgb is None else orig_rgb[y0:y1, x0:x1],
        tint_gain=tint_gain,
        shadow_lift=shadow_lift,
    )
    return frame_rgb
