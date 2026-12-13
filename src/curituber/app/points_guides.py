"""Dónde colocar los puntos que faltan: figura humana por defecto y guías de dedos y boca.

Se usa al abrir el editor (puntos no detectados) y con [G] "reagrupar". Las posiciones son
fracciones `[0, 1]` de la imagen; las de la mano se miden en el marco del antebrazo
(`along` = de codo a muñeca, `across` = perpendicular hacia el pulgar).
"""

from __future__ import annotations

import math

import numpy as np

from curituber.avatar.pose_points import EDITABLE_POINTS, ManualPoints

# Figura erguida de referencia (vista frontal) para rellenar puntos de cuerpo que faltan.
_DEFAULT_FIGURE: dict[str, tuple[float, float]] = {
    "nariz": (0.50, 0.15),
    "menton": (0.50, 0.21),
    "hombro izq": (0.60, 0.27),
    "hombro der": (0.40, 0.27),
    "codo izq": (0.67, 0.40),
    "codo der": (0.33, 0.40),
    "muneca izq": (0.72, 0.52),
    "muneca der": (0.28, 0.52),
    "cadera izq": (0.56, 0.53),
    "cadera der": (0.44, 0.53),
    "rodilla izq": (0.57, 0.73),
    "rodilla der": (0.43, 0.73),
    "tobillo izq": (0.57, 0.92),
    "tobillo der": (0.43, 0.92),
}
# Plantilla anatómica relativa a (along, across) del antebrazo en fracciones de `flen`.
_HAND_TEMPLATE: dict[tuple[str, str], tuple[float, float]] = {
    ("Thumb", "base"): (0.11, 0.13),
    ("Thumb", "mid"): (0.27, 0.24),
    ("Thumb", "tip"): (0.42, 0.30),
    ("Index", "base"): (0.31, 0.12),
    ("Index", "tip"): (0.61, 0.15),
    ("Middle", "base"): (0.33, 0.03),
    ("Middle", "tip"): (0.66, 0.03),
    ("Ring", "base"): (0.31, -0.05),
    ("Ring", "tip"): (0.60, -0.07),
    ("Pinky", "base"): (0.27, -0.13),
    ("Pinky", "tip"): (0.50, -0.17),
}


def clamp01(val: float) -> float:
    """Acota un valor a `[0, 1]` (los puntos nunca salen de la imagen)."""
    return min(1.0, max(0.0, float(val)))


def _hand_basis(
    elbow: tuple[float, float], wrist: tuple[float, float], side: str
) -> tuple[float, float, float, float, float]:
    """Marco de la mano en coordenadas de imagen: `(flen, ux, uy, px, py)`.

    `(ux, uy)` sigue el antebrazo, `(px, py)` apunta hacia el pulgar y `flen` es el largo del
    antebrazo acotado a una escala de mano real (si el codo y la muñeca coinciden se asume
    un brazo caído hacia afuera).
    """
    dx, dy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    raw_len = math.hypot(dx, dy)
    if raw_len < 1e-4:
        ux, uy = (0.35 if side == "left" else -0.35), 0.937
    else:
        ux, uy = dx / raw_len, dy / raw_len
    flen = float(np.clip(raw_len, 0.04, 0.15))
    s = 1.0 if side == "left" else -1.0
    px, py = s * uy, -s * ux
    return flen, ux, uy, px, py


def default_hand_point(
    elbow: tuple[float, float],
    wrist: tuple[float, float],
    side: str,
    fname: str,
    role: str,
    tip: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Coloca un punto orientativo de dedo junto a la muñeca (sin salir disparado lejos).

    Si ya se conoce la punta de ese dedo (`tip`), la base y el nudillo medio se ponen sobre
    la recta muñeca -> punta; si no, se usa la plantilla anatómica `_HAND_TEMPLATE`.
    """
    flen, ux, uy, px, py = _hand_basis(elbow, wrist, side)
    if tip is not None and role != "tip":
        rx, ry = tip[0] - wrist[0], tip[1] - wrist[1]
        if math.hypot(rx, ry) <= 0.20:
            al = rx * ux + ry * uy
            ac = rx * px + ry * py
            if fname == "Thumb":
                if role == "base":
                    t_al, t_ac = max(0.05 * flen, 0.25 * al), max(0.07 * flen, 0.45 * ac)
                else:
                    t_al, t_ac = 0.58 * al, 0.74 * ac
            else:
                t_al, t_ac = 0.48 * al, 0.80 * ac
            fx = wrist[0] + t_al * ux + t_ac * px
            fy = wrist[1] + t_al * uy + t_ac * py
            return clamp01(fx), clamp01(fy)

    al_f, ac_f = _HAND_TEMPLATE[(fname, role)]
    fx = wrist[0] + flen * (al_f * ux + ac_f * px)
    fy = wrist[1] + flen * (al_f * uy + ac_f * py)
    return clamp01(fx), clamp01(fy)


def estimate_missing_body_positions(points: ManualPoints) -> dict[str, tuple[float, float]]:
    """Ancla puntos de cuerpo faltantes alrededor de los sí detectados (útil en hojas 4 vistas)."""
    detected = [(n, points[n]) for n in EDITABLE_POINTS if points.get(n) is not None]
    if not detected:
        return dict(_DEFAULT_FIGURE)

    # Estimar traslación y escala lineal entre _DEFAULT_FIGURE y los puntos sí detectados.
    src_xs = np.array([_DEFAULT_FIGURE[n][0] for n, _ in detected], dtype=np.float64)
    src_ys = np.array([_DEFAULT_FIGURE[n][1] for n, _ in detected], dtype=np.float64)
    dst_xs = np.array([p[0] for _, p in detected if p is not None], dtype=np.float64)
    dst_ys = np.array([p[1] for _, p in detected if p is not None], dtype=np.float64)

    sx_span = float(src_xs.max() - src_xs.min())
    sy_span = float(src_ys.max() - src_ys.min())
    # Con muy pocos puntos (o todos en línea) la escala no se puede medir y se deja en 1.
    scale_x = 1.0
    if sx_span > 0.04:
        scale_x = float(np.clip((dst_xs.max() - dst_xs.min()) / sx_span, 0.18, 1.4))
    scale_y = 1.0
    if sy_span > 0.08:
        scale_y = float(np.clip((dst_ys.max() - dst_ys.min()) / sy_span, 0.35, 1.4))
    if sx_span <= 0.04 and sy_span > 0.08:
        scale_x = min(scale_x, scale_y)

    cx_src, cy_src = float(src_xs.mean()), float(src_ys.mean())
    cx_dst, cy_dst = float(dst_xs.mean()), float(dst_ys.mean())

    out: dict[str, tuple[float, float]] = {}
    for n in EDITABLE_POINTS:
        raw = points.get(n)
        if raw is not None:
            out[n] = (float(raw[0]), float(raw[1]))
        else:
            dx, dy = _DEFAULT_FIGURE[n]
            px = cx_dst + (dx - cx_src) * scale_x
            py = cy_dst + (dy - cy_src) * scale_y
            out[n] = (clamp01(px), clamp01(py))
    return out
