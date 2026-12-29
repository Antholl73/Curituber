"""Recorte del personaje: IS-Net, reparación de huecos y limpieza de bordes."""

from __future__ import annotations

from collections.abc import Sequence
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
_LIMB_SPAN = (0.08, 0.92)  # Tramo del hueso que se corta: lejos de las articulaciones
_LIMB_SYMMETRY = 1.25  # Cuánto más ancho puede ser un lado del miembro que el otro
_LIMB_SHARE = 0.95  # Parte de un hueco que debe caer dentro del miembro para ser suyo

Segment = tuple[np.ndarray, np.ndarray]  # Hueso (inicio, fin) en píxeles (x, y)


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
    # Regiones conexas de "no fondo + personaje": se conservan las que contienen algo del
    # personaje (el núcleo siempre cae dentro de alguna, porque `candidate` lo incluye).
    regions, _ = ndimage.label(non_bg | core)
    touching = np.unique(regions[core])
    keep = np.isin(regions, touching) & non_bg
    if not np.any(keep):
        return alpha
    return np.maximum(alpha, keep.astype(np.float32))


def repair_interior(
    rgb: np.ndarray,
    alpha: np.ndarray,
    background: np.ndarray | None,
    bone_points: np.ndarray,
    *,
    head: tuple[int, int, int, int] | None = None,
    limbs: Sequence[Segment] = (),
) -> np.ndarray:
    """Deja opaco el interior y, con fondo liso, recupera zonas borradas por parecérsele.

    Un hueco del color del fondo es ambiguo: puede ser una placa blanca o el espacio entre
    el brazo y el cuerpo. Se rellena si el modelo dudaba, si un hueso (x, y) lo atraviesa, si
    cae dentro del grosor de un brazo o pierna (`limbs`, ver `limb_holes`) o si cae entero dentro
    de `head` (x0, y0, x1, y1): en la cabeza son ojos, dientes o brillos, y dejarlos abiertos
    hunde la cara al darle volumen.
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
        # Huecos que son del personaje: los cruza un hueso o están dentro de la cabeza.
        owned = np.zeros(count + 1, dtype=bool)
        if len(bone_points):
            owned[regions[bone_points[:, 1], bone_points[:, 0]]] = True
        if head is not None:
            owned[1:] |= _inside_box(ndimage.find_objects(regions, count), head)
        if limbs:
            within = limb_holes(solid > 0, limbs)
            owned[1:] |= ndimage.mean(within, regions, np.arange(1, count + 1)) >= _LIMB_SHARE
        rim = np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]])
        is_outside = np.zeros(count + 1, dtype=bool)
        is_outside[rim] = True
        gap = np.concatenate([[False], is_gap]) & ~owned | is_outside
        gap[0] = False
        inside &= ~gap[regions]
    return np.where(inside, 1.0, repaired).astype(np.float32)


def limb_holes(solid: np.ndarray, limbs: Sequence[Segment]) -> np.ndarray:
    """Píxeles de los huecos que quedan dentro de un brazo o una pierna.

    Un brazo es casi simétrico respecto a su hueso. En cada corte perpendicular al hueso se busca
    el borde exterior de cada lado saltando huecos estrechos: si el lado con hueco acaba a la
    misma distancia que el opuesto, el hueco está dentro del miembro (un brillo del color del
    fondo). Si es el espacio entre el brazo y el cuerpo, ese lado sigue por el torso y acaba
    mucho más lejos.
    """
    marked = np.zeros(solid.shape, dtype=np.uint8)
    for start, end in limbs:
        axis = end - start
        length = float(np.hypot(*axis))
        if length < 8:
            continue
        normal = np.array([-axis[1], axis[0]]) / length
        gap = max(3, round(0.25 * length))  # Más ancho que cualquier hueco dentro del miembro
        reach = np.arange(int(0.6 * length) + gap)[None, :, None]
        cuts = max(2, round((_LIMB_SPAN[1] - _LIMB_SPAN[0]) * length))  # Uno por píxel de hueso
        along = start + np.linspace(*_LIMB_SPAN, cuts)[:, None, None] * axis
        sides = [_cut_edges(solid, along + sign * reach * normal, gap) for sign in (1, -1)]
        for (pixels, first, outer), (_, _, other) in (sides, sides[::-1]):
            holed = (outer > first) & (other > 0) & (outer <= _LIMB_SYMMETRY * other)
            for k in np.flatnonzero(holed):
                xs, ys = pixels[k, first[k] : outer[k]].T
                marked[ys, xs] = 1
    return cv2.dilate(marked, np.ones((3, 3), dtype=np.uint8)) > 0


def _cut_edges(
    solid: np.ndarray, points: np.ndarray, gap: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Píxeles de cada corte, su primer píxel sin personaje y su borde exterior.

    El borde exterior es el primer píxel tras el que vienen `gap` seguidos sin personaje
    (-1 si no está al alcance del corte).
    """
    h, w = solid.shape
    pixels = np.rint(points).astype(int)
    xs, ys = pixels[..., 0], pixels[..., 1]
    in_image = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    empty = ~(solid[ys.clip(0, h - 1), xs.clip(0, w - 1)] & in_image)
    first = np.where(empty.any(axis=1), empty.argmax(axis=1), empty.shape[1])
    outer = np.full(len(empty), -1)
    window = np.ones(gap, dtype=int)
    for k, row in enumerate(empty):
        if first[k] + gap > len(row):
            continue
        runs = np.flatnonzero(np.convolve(row[first[k] :], window, "valid") == gap)
        if len(runs):
            outer[k] = first[k] + runs[0]
    return pixels, first, outer


def _inside_box(
    slices: list[tuple[slice, slice] | None], box: tuple[int, int, int, int]
) -> np.ndarray:
    """Qué regiones (por su recuadro de `find_objects`) caben enteras en `box`."""
    x0, y0, x1, y1 = box
    return np.array(
        [
            s is not None
            and s[0].start >= y0
            and s[0].stop <= y1
            and s[1].start >= x0
            and s[1].stop <= x1
            for s in slices
        ],
        dtype=bool,
    )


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
