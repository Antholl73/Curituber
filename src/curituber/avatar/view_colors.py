"""Iguala la luz de la espalda y los perfiles a la de la vista frontal.

Cada vista de una hoja sale con su propia exposición: si el perfil es más claro que el
frente, donde se funden se ve un escalón de tono. Se comparan los mismos puntos del cuerpo
vistos desde las dos imágenes y se corrige la luz de cada vista con una sola ganancia. Por
canal no: en los canales con poco valor (el rojo de un personaje azul) el cociente es ruido
y viraba el color hacia lados opuestos en cada perfil.

Las parejas de puntos nunca casan del todo (contornos, pliegues, piezas que no se ven igual),
así que se hacen varias estimaciones independientes (por parte del cuerpo en la espalda; por
ángulo y costado en los perfiles) y solo se corrige si coinciden: si no, se queda como estaba.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from curituber.avatar.body_grid import BodyGrid
from curituber.avatar.parts import BACKGROUND, HEAD, LEGS
from curituber.avatar.side_profile import SideProfile

_INSET_CELLS = 2.0  # Celdas hacia dentro del contorno: ahí la superficie aún mira de lado
_SIDE_ANGLES = (30.0, 45.0, 60.0)  # Giro (°) desde el frente de los puntos que se comparan
_MIN_PAIRS = 20  # Puntos por estimación por debajo de los cuales no se cuenta
_SAME_CONTENT = 1.5  # Puntos con más diferencia de luz que esta (×) no muestran lo mismo
_SAME_HUE = 0.05  # Diferencia máxima de cromaticidad (r, g, b)/(r + g + b) entre las dos vistas
_AGREE = 1.2  # Cociente máximo entre los cuartiles de las estimaciones para fiarse
_DARK = 12.0  # Puntos casi negros: su cociente es solo ruido
_GAIN = (0.8, 1.25)  # Corrección máxima, por si las parejas engañan

_PROFILE_PARTS = (HEAD, *LEGS)  # Partes que se pintan con el perfil

Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]
Pairs = tuple[np.ndarray, np.ndarray]  # Colores (N, 3) del frente y de la otra vista


def _sampler(rgb: np.ndarray, sigma: float) -> Sampler:
    """Color medio (N, 3) alrededor de posiciones (u, v) [0..1] de la imagen."""
    soft = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), max(0.5, sigma))
    h, w = soft.shape[:2]

    def sample(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        col = np.clip((u * w).astype(np.int64), 0, w - 1)
        row = np.clip((v * h).astype(np.int64), 0, h - 1)
        return soft[row, col]

    return sample


def _estimate(front: np.ndarray, other: np.ndarray) -> float | None:
    """Ganancia de luz que lleva `other` a `front`; None si hay pocos puntos."""
    lum_f, lum_o = front.mean(axis=1), other.mean(axis=1)
    lit = (lum_f > _DARK) & (lum_o > _DARK)
    # Otra exposición cambia la luz pero no el matiz: si el matiz cambia, es otra cosa.
    hue_f = front / np.maximum(1e-3, 3.0 * lum_f[:, None])
    hue_o = other / np.maximum(1e-3, 3.0 * lum_o[:, None])
    lit &= np.abs(hue_f - hue_o).max(axis=1) < _SAME_HUE
    if int(lit.sum()) < _MIN_PAIRS:
        return None
    ratio = lum_f[lit] / lum_o[lit]
    typical = float(np.median(ratio))
    # Fuera de lo típico la pareja no muestra lo mismo (contorno, desajuste, otra pieza).
    same = (ratio > typical / _SAME_CONTENT) & (ratio < typical * _SAME_CONTENT)
    if int(same.sum()) < _MIN_PAIRS:
        return None
    return float(lum_f[lit][same].sum()) / max(1e-3, float(lum_o[lit][same].sum()))


def light_gain(groups: list[Pairs]) -> float:
    """Ganancia que casa la luz de la otra vista con el frente; 1 si no hay acuerdo."""
    found = np.array([e for e in (_estimate(f, o) for f, o in groups) if e is not None])
    if len(found) < 2:
        return 1.0
    low, high = np.percentile(found, (25, 75))
    if high / max(1e-6, low) > _AGREE:
        return 1.0
    return float(np.clip(np.median(found), *_GAIN))


def apply_gain(rgb: np.ndarray, gain: float) -> np.ndarray:
    """La imagen (H, W, 3) uint8 con la luz multiplicada por `gain`."""
    if abs(gain - 1.0) < 5e-3:
        return rgb
    return np.clip(rgb.astype(np.float32) * gain + 0.5, 0.0, 255.0).astype(np.uint8)


def back_pairs(
    body: BodyGrid,
    front: Sampler,
    back: Sampler,
    locate: Callable[[int, np.ndarray], np.ndarray] | None,
) -> list[Pairs]:
    """Por cada parte, colores (frente, espalda) de los mismos puntos junto al canto.

    El frente y la espalda solo ven a la vez la superficie del canto, que mira de lado.
    `locate(parte, máscara)` da las (u, v) de la vista de espaldas; None si es la misma.
    """
    padded = np.pad(body.fg, 1).astype(np.uint8)
    inside = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ring = body.fg & (np.abs(inside - _INSET_CELLS) < 0.5)
    labels = body.parts.labels
    groups: list[Pairs] = []
    for part in np.unique(labels[ring]):
        if part == BACKGROUND:
            continue
        cells = ring & (labels == part)
        if locate is None:
            uv = np.stack([body.u[cells], body.v[cells]], axis=1)
        else:
            uv = locate(int(part), cells)
        groups.append((front(body.u[cells], body.v[cells]), back(uv[:, 0], uv[:, 1])))
    return groups


def side_pairs(
    body: BodyGrid,
    front: Sampler,
    side: Sampler,
    profile: SideProfile,
    toward_x: float,
    angle_deg: float,
) -> Pairs:
    """Colores (frente, perfil) de puntos del costado que mira hacia `toward_x` (+1 o -1).

    Cada fila se toma como una elipse con el ancho de la vista frontal y el fondo del perfil,
    y se compara el punto girado `angle_deg` desde el frente. A 45° las dos vistas lo ven
    igual de sesgado, así que la sombra del dibujo pesa lo mismo en las dos.
    """
    labels = body.parts.labels
    turn = np.radians(angle_deg)
    rows, cols = [], []
    for row in range(body.fg.shape[0]):
        drawn = np.flatnonzero(body.fg[row])
        if len(drawn) < 6:
            continue
        # Solo la pieza exterior de la fila: el interior (entre las piernas) no se ve de lado.
        pieces = np.split(drawn, np.flatnonzero(np.diff(drawn) > 1) + 1)
        piece = pieces[-1] if toward_x > 0 else pieces[0]
        edge = int(piece[-1] if toward_x > 0 else piece[0])
        inset = 0.5 * len(piece) * (1.0 - float(np.sin(turn)))
        col = round(edge - toward_x * inset)
        if labels[row, edge] in _PROFILE_PARTS and labels[row, col] in _PROFILE_PARTS:
            rows.append(row)
            cols.append(col)
    if not rows:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    u, v = body.u[rows, cols], body.v[rows, cols]
    ahead, behind = profile.depth_at(v)
    z = 0.5 * (ahead - behind) + 0.5 * (ahead + behind) * np.cos(turn)
    side_u, side_v = profile.locate(v, z)
    shown = profile.shows_body(side_u, side_v)
    return front(u[shown], v[shown]), side(side_u[shown], side_v[shown])


def match_views(
    body: BodyGrid,
    front_rgb: np.ndarray,
    back_rgb: np.ndarray,
    locate_back: Callable[[int, np.ndarray], np.ndarray] | None,
    sides: dict[str, tuple[np.ndarray, SideProfile]],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Espalda y perfiles (RGB uint8) corregidos para que casen con el frente."""
    sigma = front_rgb.shape[0] / body.fg.shape[0]  # Una celda de la malla, en píxeles
    front = _sampler(front_rgb, sigma)
    back_groups = back_pairs(body, front, _sampler(back_rgb, sigma), locate_back)
    back = apply_gain(back_rgb, light_gain(back_groups))
    # Los perfiles se corrigen juntos, con una sola ganancia: si la hoja los sacó con otra
    # exposición que el frente, se nota igual en los dos costados. Si cada costado pide una
    # cosa (uno más claro y otro más oscuro), es la luz lateral del frente o un mal emparejado,
    # y corregirlos por separado empeoraba la mitad de las veces el salto donde se funden.
    groups: list[Pairs] = []
    for name, (rgb, profile) in sides.items():
        side = _sampler(rgb, sigma)
        # Con un solo perfil, sirve para los dos costados.
        facing = (+1.0, -1.0) if len(sides) == 1 else ((+1.0,) if name == "left" else (-1.0,))
        groups += [
            side_pairs(body, front, side, profile, toward, angle)
            for toward in facing
            for angle in _SIDE_ANGLES
        ]
    gain = light_gain(groups)
    return back, {name: apply_gain(rgb, gain) for name, (rgb, _) in sides.items()}
