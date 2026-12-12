"""Recorte del personaje: IS-Net, reparación de huecos y limpieza de bordes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from curituber.avatar.onnx_runner import run_once

_SOLID = 0.35
_FLAT_BORDER_FRAC = 0.85  # Fracción del borde con el mismo color para tratar el fondo como liso
_FLAT_TOLERANCE = 10  # Diferencia máxima por canal (0..255) contra el color del fondo
_MIN_GAP = 1e-4  # Huecos menores (fracción de la imagen) se rellenan siempre


def has_usable_alpha(rgba: np.ndarray) -> bool:
    alpha = rgba[:, :, 3]
    transparent_frac = float(np.mean(alpha < 25))
    solid_frac = float(np.mean(alpha > 230))
    return transparent_frac >= 0.05 and solid_frac >= 0.03


def decontaminate_edges(
    rgb: np.ndarray,
    alpha: np.ndarray,
    iters: int = 8,
    *,
    background: np.ndarray | None = None,
) -> np.ndarray:
    """Extiende colores del frente hacia los bordes para evitar halos del color del fondo."""
    h, w = alpha.shape
    out = rgb.astype(np.float32)
    solid = (alpha >= 0.72).astype(np.uint8)
    # Se descarta también el filo opaco: suele traer mezclado el color del fondo.
    valid = cv2.erode(solid, np.ones((5, 5), np.uint8)) > 0
    if background is not None and np.any(valid):
        bg = np.asarray(background, dtype=np.float32)
        deep = cv2.erode(solid, np.ones((9, 9), np.uint8)) > 0
        rim_band = valid & ~deep
        bg_dist = np.abs(out - bg).max(axis=2)
        # En fondos lisos (p. ej. blanco JPEG), el halo de IS-Net puede superar 2 px;
        # si la prenda real es blanca, el interior (`deep`) la vuelve a propagar blanca.
        cleaned = valid & ~(rim_band & (bg_dist <= 65.0))
        if np.any(cleaned):
            valid = cleaned
            iters = max(iters, 10)
    if not np.any(valid):
        valid = alpha >= 0.72
    if not np.any(valid):
        valid = alpha >= 0.25
    if not np.any(valid):
        return rgb.copy()

    cur_valid = valid.copy()
    for _ in range(iters):
        if np.all(cur_valid):
            break
        # Promediar vecinos válidos desplazados 1px en las 4 direcciones principales.
        acc = np.zeros_like(out)
        cnt = np.zeros((h, w, 1), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)):
            y0, y1 = max(0, -dy), h - max(0, dy)
            x0, x1 = max(0, -dx), w - max(0, dx)
            sy0, sy1 = y0 + dy, y1 + dy
            sx0, sx1 = x0 + dx, x1 + dx
            m = cur_valid[sy0:sy1, sx0:sx1, None]
            acc[y0:y1, x0:x1] += np.where(m, out[sy0:sy1, sx0:sx1], 0.0)
            cnt[y0:y1, x0:x1] += m.astype(np.float32)
        fill = (~cur_valid) & (cnt[:, :, 0] > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill]
        cur_valid |= fill

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def prune_small_islands(alpha: np.ndarray, min_rel_area: float = 0.02) -> np.ndarray:
    """Conserva componentes relevantes del frente eliminando motas aisladas de segmentación."""
    binary = (alpha > _SOLID).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 2:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(np.max(areas)) if len(areas) else 0
    keep = np.zeros_like(binary, dtype=bool)
    for label_id in range(1, n_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= max(64, int(max_area * min_rel_area)):
            keep |= labels == label_id
    # Mantener borde suave cerca de los componentes conservados.
    keep_dilated = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    return np.where(keep_dilated, alpha, 0.0)


def flat_background_color(rgb: np.ndarray) -> np.ndarray | None:
    """Color del fondo si es liso (dibujos y renders sobre blanco); None si no lo es."""
    rows = np.concatenate([rgb[:4], rgb[-4:]]).reshape(-1, 3)
    cols = np.concatenate([rgb[:, :4], rgb[:, -4:]], axis=1).reshape(-1, 3)
    border = np.concatenate([rows, cols]).astype(np.int16)
    color = np.median(border, axis=0)
    uniform = np.abs(border - color).max(axis=1) <= _FLAT_TOLERANCE
    return color if float(np.mean(uniform)) >= _FLAT_BORDER_FRAC else None


def recover_flat_bg_attached(
    rgb: np.ndarray,
    alpha: np.ndarray,
    background: np.ndarray | None,
    *,
    color_threshold: int = 24,
) -> np.ndarray:
    """Recupera partes exteriores de color sólido (p. ej. pies naranjas) borradas por IS-Net.

    Solo en fondos lisos confirmados: rellena píxeles claramente distintos del fondo que tocan
    directamente al personaje ya segmentado, dejando huecos del color del fondo abiertos.
    """
    if background is None:
        return alpha
    core = alpha > _SOLID
    if not np.any(core):
        return alpha
    non_bg = np.abs(rgb.astype(np.int16) - background).max(axis=2) >= color_threshold
    # Puente de 2 px para tolerar antialiasing JPEG entre cuerpo y calzado/accesorios.
    bridged = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    candidate = non_bg | core
    regions, count = ndimage.label(candidate)
    if not count:
        return alpha
    touching = np.unique(regions[core & (regions > 0)])
    if len(touching) == 0:
        touching = np.unique(regions[bridged & candidate & (regions > 0)])
    keep = np.isin(regions, touching) & non_bg
    if not np.any(keep):
        return alpha
    return np.maximum(alpha, keep.astype(np.float32))


def repair_interior(
    rgb: np.ndarray,
    alpha: np.ndarray,
    background: np.ndarray | None,
    bone_points: np.ndarray,
) -> np.ndarray:
    """Deja opaco el interior y, con fondo liso, recupera zonas borradas por parecérsele.

    Un hueco del color del fondo es ambiguo: puede ser una placa blanca o el espacio entre
    el brazo y el cuerpo. Se rellena si el modelo dudaba o si un hueso (x, y) lo atraviesa.
    """
    radius = max(2, int(round(0.008 * max(alpha.shape))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    solid = (alpha > _SOLID).astype(np.uint8)
    repaired = np.where(cv2.erode(solid, kernel) > 0, 1.0, alpha).astype(np.float32)
    if background is None:
        return repaired

    closed = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, kernel) > 0
    inside = ndimage.binary_fill_holes(closed)
    flat = np.abs(rgb.astype(np.int16) - background).max(axis=2) <= _FLAT_TOLERANCE
    regions, count = ndimage.label(flat)
    if count:
        is_gap = ndimage.mean(alpha, regions, np.arange(1, count + 1)) < _SOLID
        is_gap &= ndimage.sum_labels(flat, regions, np.arange(1, count + 1)) > _MIN_GAP * flat.size
        crossed = np.zeros(count + 1, dtype=bool)
        if len(bone_points):
            crossed[regions[bone_points[:, 1], bone_points[:, 0]]] = True
        rim = np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]])
        is_outside = np.zeros(count + 1, dtype=bool)
        is_outside[rim] = True
        gap = np.concatenate([[False], is_gap]) & ~crossed | is_outside
        gap[0] = False
        inside &= ~gap[regions]
    return np.where(inside, 1.0, repaired).astype(np.float32)


def segment_foreground_isnet(
    rgb: np.ndarray,
    isnet_model_path: Path,
    *,
    prefer_gpu: bool = True,
    input_size: int = 1024,
) -> np.ndarray:
    """Separa personaje y fondo con `isnet-general-use.onnx`."""
    h, w = rgb.shape[:2]
    resized = np.asarray(
        Image.fromarray(rgb).resize((input_size, input_size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    tensor = np.transpose((resized / 255.0) - 0.5, (2, 0, 1))[None, ...]
    matte = np.squeeze(run_once(isnet_model_path, tensor, prefer_gpu=prefer_gpu)[0])
    matte = matte.astype(np.float32)

    lo, hi = float(matte.min()), float(matte.max())
    if hi - lo > 1e-4 and (lo < 0.0 or hi > 1.0):
        matte = (matte - lo) / (hi - lo)
    matte_full = cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR)
    matte_full = np.clip((matte_full - 0.12) / 0.76, 0.0, 1.0).astype(np.float32)
    return prune_small_islands(matte_full)
