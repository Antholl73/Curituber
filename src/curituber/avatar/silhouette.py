"""Lectura geométrica de la silueta: anclajes de respaldo cuando no hay pose fiable."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_SOLID = 0.35
Point = tuple[float, float]


@dataclass(frozen=True)
class SilhouetteGuess:
    """Anclajes estimados solo con el contorno, en [0..1] de la imagen recortada."""

    is_full_body: bool
    center_x: float
    top_y: float
    bottom_y: float
    neck_y: float
    hip_y: float
    sh_l: Point
    sh_r: Point
    hip_l: Point
    hip_r: Point


def _row_bounds(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (valid, x_min_norm, x_max_norm) por fila."""
    h, w = alpha.shape
    mask = alpha > 0.35
    valid = np.any(mask, axis=1)
    x_min = np.full((h,), 0.5, dtype=np.float32)
    x_max = np.full((h,), 0.5, dtype=np.float32)
    for y in range(h):
        if not valid[y]:
            continue
        xs = np.where(mask[y])[0]
        x_min[y] = float(xs[0]) / max(1, w - 1)
        x_max[y] = float(xs[-1]) / max(1, w - 1)
    return valid, x_min, x_max


def detect_leg_split(alpha: np.ndarray, y_start: float, y_end: float, center_x: float) -> bool:
    """Detecta si existe separación entre ambas piernas en la parte inferior."""
    h, w = alpha.shape
    cx = int(np.clip(round(center_x * w), 1, max(1, w - 2)))
    y0 = int(np.clip(round(y_start * h), 0, h - 1))
    y1 = int(np.clip(round(y_end * h), y0 + 1, h))
    half = max(2, int(w * 0.04))
    band = alpha[y0:y1, max(0, cx - half) : min(w, cx + half + 1)] <= 0.35
    if band.size == 0:
        return False
    # Basta que alguna columna cercana al eje central tenga hueco claro entre piernas (>=35% filas)
    return float(np.max(np.mean(band, axis=0))) >= 0.35


def snap_to_silhouette(alpha: np.ndarray, x: float, y: float) -> tuple[float, float]:
    h, w = alpha.shape
    px = int(np.clip(round(x * (w - 1)), 0, w - 1))
    py = int(np.clip(round(y * (h - 1)), 0, h - 1))
    if alpha[py, px] > 0.35:
        return float(px) / max(1, w - 1), float(py) / max(1, h - 1)

    r = max(4, int(max(h, w) * 0.04))
    y0, y1 = max(0, py - r), min(h, py + r + 1)
    x0, x1 = max(0, px - r), min(w, px + r + 1)
    fy, fx = np.where(alpha[y0:y1, x0:x1] > 0.35)
    if len(fx) == 0:
        return float(x), float(y)
    dists = (fx + x0 - px) ** 2 + (fy + y0 - py) ** 2
    idx = int(np.argmin(dists))
    return float(fx[idx] + x0) / max(1, w - 1), float(fy[idx] + y0) / max(1, h - 1)


def _find_neck_and_shoulders(
    valid: np.ndarray,
    widths: np.ndarray,
    top_y: int,
    bot_y: int,
) -> tuple[float, float, float]:
    span = max(16, bot_y - top_y)
    # El cuello es el mínimo de ancho entre 14% y 40% desde la coronilla.
    lo_n = top_y + int(0.14 * span)
    hi_n = min(bot_y - 4, top_y + int(0.40 * span))
    neck_slice = widths[lo_n:hi_n]
    neck_y = (
        float(lo_n + int(np.argmin(neck_slice))) / max(1, len(valid) - 1)
        if len(neck_slice) > 0
        else float(top_y + 0.22 * span) / max(1, len(valid) - 1)
    )
    # Hombros donde la silueta se ensancha tras el cuello (evita bajar hasta codos abiertos).
    ny_px = int(round(neck_y * (len(valid) - 1)))
    lo_s = min(bot_y - 2, ny_px + int(0.02 * span))
    hi_s = min(bot_y - 1, ny_px + int(0.16 * span))
    sh_slice = widths[lo_s:hi_s]
    if len(sh_slice) > 0:
        neck_w = float(widths[min(ny_px, len(widths) - 1)])
        thresh = neck_w + 0.55 * max(0.02, float(np.max(sh_slice)) - neck_w)
        hits = np.where(sh_slice >= thresh)[0]
        sh_px_idx = lo_s + (int(hits[0]) if len(hits) else int(np.argmax(sh_slice)))
        sh_y = float(sh_px_idx) / max(1, len(valid) - 1)
    else:
        sh_y = neck_y + 0.06
    sh_px = int(np.clip(round(sh_y * (len(valid) - 1)), 0, len(widths) - 1))
    sh_half_w = min(0.24, max(0.08, float(widths[sh_px]) * 0.42))
    return neck_y, sh_y, sh_half_w


def head_top_above(alpha: np.ndarray, x: float, y: float) -> float:
    """Sube desde la cara hasta salir de la silueta: ignora espadas o alas por encima."""
    h, w = alpha.shape
    cx = int(np.clip(round(x * (w - 1)), 0, w - 1))
    row = int(np.clip(round(y * (h - 1)), 0, h - 1))
    half = max(1, int(0.02 * w))
    band = np.any(alpha[:, max(0, cx - half) : cx + half + 1] > _SOLID, axis=1)
    while row > 0 and band[row - 1]:
        row -= 1
    return row / max(1, h - 1)


def guess_from_silhouette(alpha: np.ndarray) -> SilhouetteGuess:
    """Estima cuello, hombros y cadera usando únicamente los anchos del contorno."""
    h, w = alpha.shape
    valid, x_min, x_max = _row_bounds(alpha)
    ys = np.where(valid)[0]
    top_px, bot_px = int(ys[0]), int(ys[-1])
    top_y = float(top_px) / max(1, h - 1)
    bot_y = float(bot_px) / max(1, h - 1)
    fg_h = max(0.15, bot_y - top_y)

    widths = np.where(valid, x_max - x_min, 0.0)
    upper_end = top_px + max(1, int(0.60 * (bot_px - top_px)))
    center_x = float(
        np.median(0.5 * (x_min[top_px:upper_end] + x_max[top_px:upper_end]))
    )
    leg_split = detect_leg_split(alpha, top_y + 0.62 * fg_h, bot_y - 0.04 * fg_h, center_x)
    slimness = (h / max(1, w)) * (fg_h / max(0.1, float(np.percentile(widths[ys], 90))))
    is_full_body = bool(leg_split or slimness >= 2.25)

    neck_y, sh_y, sh_half = _find_neck_and_shoulders(valid, widths, top_px, bot_px)
    hip_y = top_y + 0.50 * fg_h if is_full_body else bot_y - 0.05 * fg_h
    hip_half = sh_half * 0.65
    # En imagen +X es derecha de pantalla (lado IZQUIERDO anatómico del avatar frontal).
    return SilhouetteGuess(
        is_full_body=is_full_body,
        center_x=center_x,
        top_y=top_y,
        bottom_y=bot_y,
        neck_y=neck_y,
        hip_y=hip_y,
        sh_l=snap_to_silhouette(alpha, center_x + sh_half, sh_y),
        sh_r=snap_to_silhouette(alpha, center_x - sh_half, sh_y),
        hip_l=(center_x + hip_half, hip_y),
        hip_r=(center_x - hip_half, hip_y),
    )
