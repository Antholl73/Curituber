"""Ojos del personaje: recuadros y si se ven de verdad.

Para parpadear sin otra imagen el shader estira hacia abajo el párpado que ya hay en la textura;
aquí se decide dónde está cada ojo, de qué tamaño, y si hay ojo (un visor oscuro no parpadea).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from curituber.avatar.face_box import FacialFeatureBox, patch_bounds
from curituber.avatar.face_landmarks import Box2, LandmarkBoxes
from curituber.avatar.landmarks import CharacterLayout

_SKIN_FALLBACK = (0.86, 0.70, 0.62)
_MIN_CONTRAST = 0.035  # Parte del recuadro que debe distinguirse de la piel
_MAX_DARK = 0.80  # Más oscuro que esto es un visor o unas gafas: no hay párpado que cerrar


@dataclass(frozen=True)
class DetectedEyes:
    """Los dos ojos (izq/der del personaje)."""

    left: FacialFeatureBox
    right: FacialFeatureBox


def fallback_eyes(layout: CharacterLayout) -> tuple[Box2, Box2]:
    """Ojos izq y der del personaje a partir de los puntos de la pose y las proporciones."""
    gap = max(0.02, abs(layout.eye_l_xy[0] - layout.eye_r_xy[0]))
    rx = 0.25 * gap
    ry = 0.5 * rx * layout.aspect_w_over_h  # Ojo ~2:1; el alto se mide en fracciones de la altura
    return (layout.eye_l_xy, (rx, ry)), (layout.eye_r_xy, (rx, ry))


def _ring_mask(shape: tuple[int, int], box: FacialFeatureBox) -> tuple[slice, slice, np.ndarray]:
    """Anillo alrededor del recuadro, en la mitad baja (mejilla: sin cejas ni flequillo)."""
    h, w = shape
    x0, y0, x1, y1 = patch_bounds(
        box.center_uv, (box.radius_uv[0] * 2.6, box.radius_uv[1] * 2.6), h, w
    )
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx = (xs + 0.5) / w - box.center_uv[0]
    ny = (ys + 0.5) / h - box.center_uv[1]
    dist = np.hypot(nx / max(1e-6, box.radius_uv[0]), ny / max(1e-6, box.radius_uv[1]))
    ring = (dist >= 1.3) & (dist <= 2.4)
    return slice(y0, y1), slice(x0, x1), ring & (ny > -0.2 * box.radius_uv[1])


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def skin_around(
    rgb: np.ndarray, alpha: np.ndarray, boxes: list[FacialFeatureBox]
) -> tuple[float, float, float]:
    """Color de la piel junto a los ojos (mediana, sin pelo ni trazos oscuros), en [0, 1]."""
    samples = []
    for box in boxes:
        rows, cols, ring = _ring_mask(alpha.shape, box)
        keep = ring & (alpha[rows, cols] >= 0.6)
        if int(keep.sum()) >= 12:
            samples.append(rgb[rows, cols][keep].astype(np.float32))
    if not samples:
        return _SKIN_FALLBACK
    skin = np.concatenate(samples)
    skin = skin[_luma(skin) >= 0.6 * float(np.median(_luma(skin)))]
    return tuple(float(c) / 255.0 for c in np.median(skin, axis=0))  # type: ignore[return-value]


def _eye_pixels(rgb: np.ndarray, alpha: np.ndarray, box: FacialFeatureBox) -> np.ndarray:
    """Píxeles (N, 3) del recuadro que pertenecen al personaje."""
    x0, y0, x1, y1 = patch_bounds(box.center_uv, box.radius_uv, *alpha.shape)
    inside = alpha[y0:y1, x0:x1] >= 0.45
    return rgb[y0:y1, x0:x1][inside].astype(np.float32)


def eye_evidence(
    rgb: np.ndarray, alpha: np.ndarray, box: FacialFeatureBox, skin: tuple[float, float, float]
) -> tuple[float, float]:
    """`(contraste, oscuridad)` alrededor del ojo: cuánto se distingue de la piel y cuánto es negro.

    Se mide algo más allá de la abertura (pestañas y algo de piel): un iris grande y oscuro no debe
    confundirse con un visor.
    """
    rx, ry = box.radius_uv
    px = _eye_pixels(rgb, alpha, replace(box, radius_uv=(rx * 1.1, ry * 1.25)))
    if len(px) < 9:
        return 0.0, 1.0
    contrast = float((np.linalg.norm(px - np.array(skin) * 255.0, axis=1) > 40.0).mean())
    return contrast, float((_luma(px) < 55.0).mean())


def _run_around(flags: np.ndarray, start: int) -> tuple[int, int] | None:
    """Tramo seguido de `flags` que contiene `start` (tolera huecos de un píxel)."""
    if not flags[start]:
        return None
    lo = hi = start
    while lo - 1 >= 0 and (flags[lo - 1] or (lo - 2 >= 0 and flags[lo - 2])):
        lo -= 1
    while hi + 1 < len(flags) and (flags[hi + 1] or (hi + 2 < len(flags) and flags[hi + 2])):
        hi += 1
    return lo, hi


def fit_to_opening(
    rgb: np.ndarray, alpha: np.ndarray, box: FacialFeatureBox, skin: tuple[float, float, float]
) -> FacialFeatureBox:
    """Ajusta un recuadro aproximado a la abertura del ojo: lo que no es piel alrededor del centro.

    El parpadeo junta los bordes del recuadro: si el ojo dibujado es más alto o ancho que el
    recuadro, un trozo quedaría a la vista con el ojo cerrado; si es mucho más grande, los
    párpados arrastrarían las cejas. Solo se usa con cajas estimadas por proporciones: en caras
    reales la piel de alrededor (sombras, cejas, gafas) haría crecer la caja de más.
    """
    h, w = alpha.shape
    cx, cy = box.center_uv[0] * w, box.center_uv[1] * h
    rx, ry = max(1.0, box.radius_uv[0] * w), max(1.0, box.radius_uv[1] * h)
    x0, x1 = int(max(0, cx - 2.5 * rx)), int(min(w, cx + 2.5 * rx + 1))
    y0, y1 = int(max(0, cy - 3.0 * ry)), int(min(h, cy + 3.0 * ry + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return box
    patch = rgb[y0:y1, x0:x1].astype(np.float32)
    eye = (np.linalg.norm(patch - np.array(skin) * 255.0, axis=2) > 55.0) & (
        alpha[y0:y1, x0:x1] >= 0.45
    )
    mid_cols = slice(int(max(0, cx - 0.5 * rx - x0)), int(cx + 0.5 * rx - x0) + 1)
    rows = _run_around(eye[:, mid_cols].mean(axis=1) > 0.3, int(cy - y0))
    if rows is None:
        return box
    cols = _run_around(eye[rows[0] : rows[1] + 1].mean(axis=0) > 0.3, int(cx - x0))
    if cols is None:
        return box
    # Sin pasarse: una caja mayor que el ojo arrastraría cejas o pelo al cerrar.
    new_ry = float(np.clip(0.54 * (rows[1] - rows[0] + 1), 0.6 * ry, 1.8 * ry))
    new_rx = float(np.clip(0.54 * (cols[1] - cols[0] + 1), 0.6 * rx, 1.5 * rx))
    center = ((x0 + 0.5 * (cols[0] + cols[1] + 1)) / w, (y0 + 0.5 * (rows[0] + rows[1] + 1)) / h)
    return replace(box, center_uv=center, radius_uv=(new_rx / w, new_ry / h))


def _manual_box(
    name: str,
    auto: Box2,
    manual: dict[str, tuple[float, float] | None],
    sizes: dict[str, tuple[float, float]],
) -> FacialFeatureBox | None:
    """El ojo tal como lo dejó la persona en el editor; None si no lo tocó."""
    if name not in manual:
        return None
    center = manual[name]
    if center is None:
        return FacialFeatureBox(False, auto[0], auto[1], 0.0, "manual")
    return FacialFeatureBox(True, center, sizes.get(name, auto[1]), 1.0, "manual")


def detect_eyes(
    rgb: np.ndarray,
    alpha: np.ndarray,
    layout: CharacterLayout,
    landmarks: LandmarkBoxes | None,
    *,
    manual_face: dict[str, tuple[float, float] | None],
    manual_sizes: dict[str, tuple[float, float]],
) -> DetectedEyes:
    """Recuadros de los dos ojos, con lo marcado a mano por encima de lo detectado."""
    fb_l, fb_r = fallback_eyes(layout)
    if landmarks is not None and landmarks.eye_image_left and landmarks.eye_image_right:
        # El ojo de la derecha de la imagen es el izquierdo del personaje.
        autos = {"eye_l": landmarks.eye_image_right, "eye_r": landmarks.eye_image_left}
        source = "mediapipe"
    else:
        autos, source = {"eye_l": fb_l, "eye_r": fb_r}, "visual"

    skin = skin_around(
        rgb,
        alpha,
        [FacialFeatureBox(True, c, r, 1.0, source) for c, r in autos.values()],
    )
    found: dict[str, FacialFeatureBox] = {}
    for name, auto in autos.items():
        box = _manual_box(name, auto, manual_face, manual_sizes)
        if box is None:
            candidate = FacialFeatureBox(True, auto[0], auto[1], 0.8, source)
            contrast, dark = eye_evidence(rgb, alpha, candidate, skin)
            # Con MediaPipe el ojo ya está localizado: solo se descartan los visores oscuros.
            real = dark < _MAX_DARK and (source == "mediapipe" or contrast >= _MIN_CONTRAST)
            box = FacialFeatureBox(real, auto[0], auto[1], contrast, source if real else "absent")
            if real and source == "visual":  # Lo estimado por proporciones se ajusta al dibujo
                box = fit_to_opening(rgb, alpha, box, skin)
        found[name] = box
    return DetectedEyes(left=found["eye_l"], right=found["eye_r"])
