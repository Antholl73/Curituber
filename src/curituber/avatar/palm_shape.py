"""Palma de una mano con dedos 3D: dónde se corta y cuánto abulta, para que no haya escalón.

La rejilla infla la mano como si fuera un brazo ancho: de perfil, la palma abultaba unas cuatro
veces lo que un dedo, y las cápsulas de `finger_capsules` asomaban de su canto como palitos.
Aquí la palma se recorta por los nudillos siguiendo el arco exacto (no la escalera de celdas),
con la membrana pulgar-índice colgando del nudillo del pulgar y estirándose con él, y se afina
de la muñeca hacia los dedos hasta el grosor de la raíz de los dedos.
Todo se mide en el marco de la mano enderezada: `along` hacia los dedos, `across` hacia arriba.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from curituber.avatar.finger_capsules import ROOT_FLARE_UP, VERTICAL_RATIO
from curituber.avatar.hand_rig import FOUR_FINGERS, FingerSpec
from curituber.avatar.parts import L_ARM
from curituber.avatar.rest_skeleton import Joint
from curituber.core.math3d import smoothstep
from curituber.retarget.skeleton import CANONICAL_BONES

_KNUCKLE_BAND_M = 0.012  # Franja antes de los nudillos donde se mide el grosor de la palma
_TAPER_START_M = -0.015  # El afinado empieza algo antes de la muñeca, en el antebrazo
_KNUCKLE_EXTRA = 1.08  # Junto a los nudillos la palma abulta apenas más que la raíz del dedo
# Lo más que se mueve una celda del corte para caer sobre el arco. Más de una celda porque, con
# la mano ya enderezada, la rejilla va girada y la vecina recortada puede quedar en diagonal.
_SNAP_CELLS = 1.5
_FREE_THUMB_EDGE = 1.05  # Ancho, en radios, de la parte suelta del pulgar 2D que se recorta
_WEB_REACH_M = 0.025  # Hasta dónde, desde el pulgar, la membrana todavía lo sigue al moverse
_KERNEL = np.ones((3, 3), dtype=np.uint8)


def hand_coords(
    posed_xy: np.ndarray, part: int, rest: dict[str, Joint]
) -> tuple[np.ndarray, np.ndarray]:
    """`(along, across)` en metros de cada punto ya enderezado, respecto a la muñeca."""
    prefix = "left" if part == L_ARM else "right"
    side = 1.0 if part == L_ARM else -1.0
    wx, wy, _ = rest[f"{prefix}Hand"]
    return (posed_xy[:, 0] - wx) * side, posed_xy[:, 1] - wy


@dataclass(frozen=True)
class _Thumb:
    """Pulgar en el plano de la mano: metacarpo (base -> nudillo) y parte suelta (-> punta)."""

    base: np.ndarray  # (along, across) de la base (CMC)
    mid: np.ndarray  # (along, across) del nudillo (MCP): ahí acaba la membrana
    u1: np.ndarray  # Dirección del metacarpo
    n1: np.ndarray  # Su perpendicular hacia el índice
    len1: float
    u2: np.ndarray  # Dirección de la parte suelta
    n2: np.ndarray  # Su perpendicular hacia el índice
    radius: float


def _thumb_frame(thumb: FingerSpec, index: FingerSpec) -> _Thumb:
    base, mid, tip = (
        np.array(p, dtype=np.float64) for p in (thumb.base_local, thumb.mid_local, thumb.tip_local)
    )
    toward_index = np.array(index.base_local, dtype=np.float64)

    def axis(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        vec = end - start
        length = max(1e-4, float(np.hypot(*vec)))
        u = vec / length
        n = np.array([-u[1], u[0]])
        return u, (n if float((toward_index - start) @ n) > 0.0 else -n), length

    u1, n1, len1 = axis(base, mid)
    u2, n2, _ = axis(mid, tip)
    return _Thumb(base, mid, u1, n1, len1, u2, n2, thumb.radius_m)


def trim_palm(
    mask: np.ndarray,
    posed_xy: np.ndarray,
    progress: np.ndarray,
    reach_m: np.ndarray,
    part: int,
    rest: dict[str, Joint],
    fingers: list[FingerSpec],
    cell_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Quita los dedos 2D planos; la palma y la membrana del pulgar quedan intactas.

    Devuelve la máscara recortada y, por celda, cuánto mover (x, y) el borde del corte para
    que siga el arco de los nudillos y el canto del pulgar en vez de la escalera de la rejilla.
    """
    al, ac = hand_coords(posed_xy, part, rest)
    pts = np.stack([al, ac], axis=1)
    by_name = {f.name: f for f in fingers}
    four = sorted((by_name[n] for n in FOUR_FINGERS), key=lambda f: f.base_local[1])
    index_f = by_name["Index"]
    thumb = _thumb_frame(by_name["Thumb"], index_f)

    # Arco continuo: Meñique -> Anular -> Medio -> Índice -> membrana -> nudillo del pulgar.
    # La membrana pulgar-índice cuelga del nudillo (MCP) del pulgar, como en una mano real; si
    # bajara hasta su base, quedaría una muesca honda entre los dos dedos.
    arc_pts = [(f.base_local[1], f.base_local[0] + 0.012) for f in four]
    ix_edge_ac = index_f.base_local[1] + index_f.radius_m
    web_n = thumb.n1 + thumb.n2
    web = thumb.mid + web_n / max(1e-6, float(np.hypot(*web_n))) * thumb.radius
    if web[1] > ix_edge_ac + 0.004:
        arc_pts.append((ix_edge_ac, index_f.base_local[0] + 0.008))
    if web[1] > index_f.base_local[1] + 0.004:
        arc_pts.append((float(web[1]), float(web[0])))
    arc_pts.sort(key=lambda p: p[0])
    arc_ac = np.array([p[0] for p in arc_pts], dtype=np.float64)
    arc_al = np.array([p[1] for p in arc_pts], dtype=np.float64)
    to_arc = np.interp(ac, arc_ac, arc_al) - al  # > 0: por dentro del arco

    # El pulgar 2D: se quita la mitad exterior del metacarpo (la tapa la cápsula, y la interior
    # es carne de la palma) y entera la parte suelta, más allá del nudillo.
    rel1, rel2 = pts - thumb.base, pts - thumb.mid
    t1, inner1 = rel1 @ thumb.u1, rel1 @ thumb.n1  # inner > 0: del lado del índice
    t2, inner2 = rel2 @ thumb.u2, rel2 @ thumb.n2
    free_edge = _FREE_THUMB_EDGE * thumb.radius
    outer = (t1 > 0.006) & (inner1 < 0.0)
    loose = (t2 > 0.0) & (inner2 < free_edge)

    keep = (progress <= 2.02) | (reach_m >= 0.14) | ((to_arc >= 0.0) & ~outer & ~loose)
    rows, cols = np.nonzero(mask)
    trimmed = np.zeros_like(mask, dtype=bool)
    trimmed[rows[keep], cols[keep]] = True
    removed = mask & ~trimmed
    edge = (cv2.dilate(removed.astype(np.uint8), _KERNEL) > 0)[rows, cols] & keep

    # Cada celda del corte se lleva hasta la línea más cercana: arco, eje del metacarpo o canto
    # de la parte suelta. Sin esto el borde seguiría la escalera de la rejilla.
    dist = np.stack(
        [to_arc, np.where(t1 > 0.006, inner1, -1.0), np.where(t2 > 0.0, inner2 - free_edge, -1.0)],
        axis=1,
    )
    step = _SNAP_CELLS * cell_m
    dist = np.where(edge[:, None] & (dist >= 0.0) & (dist <= step), dist, np.inf)
    best = np.argmin(dist, axis=1)
    move = np.where(np.isfinite(dist[np.arange(len(best)), best]), dist.min(axis=1), 0.0)
    ways = np.stack([np.array([1.0, 0.0]), -thumb.n1, -thumb.n2])[best]
    side = 1.0 if part == L_ARM else -1.0
    shift = np.zeros((*mask.shape, 2), dtype=np.float32)
    shift[rows, cols, 0] = side * move * ways[:, 0]
    shift[rows, cols, 1] = move * ways[:, 1]
    return trimmed, shift


def thumb_web_weights(
    posed_xy: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    part: int,
    rest: dict[str, Joint],
    fingers: list[FingerSpec],
) -> tuple[np.ndarray, np.ndarray]:
    """La membrana y la carne junto al metacarpo siguen al pulgar cuando este se mueve.

    Usa el cuarto hueco de pesos (el de `Fingers`, vacío cuando hay dedos 3D): cuanto más cerca
    del metacarpo y de su nudillo, más pesa el hueso del pulgar; así la membrana se estira con
    él en vez de quedarse atrás como una aleta.
    """
    by_name = {f.name: f for f in fingers}
    thumb = _thumb_frame(by_name["Thumb"], by_name["Index"])
    al, ac = hand_coords(posed_xy, part, rest)
    rel = np.stack([al, ac], axis=1) - thumb.base
    t1 = np.clip((rel @ thumb.u1) / thumb.len1, 0.0, 1.0)
    gap = np.hypot(*(rel - t1[:, None] * thumb.len1 * thumb.u1).T)
    near = 1.0 - smoothstep(gap, thumb.radius, thumb.radius + _WEB_REACH_M)
    follow = np.where(weights[:, 3] > 0.0, 0.0, near * smoothstep(t1, 0.0, 0.4))
    prefix = "left" if part == L_ARM else "right"
    joints, weights = joints.copy(), weights * (1.0 - follow)[:, None]
    joints[:, 3] = CANONICAL_BONES.index(f"{prefix}Thumb")
    weights[:, 3] = follow
    return joints, weights.astype(np.float32)


def thin_palm(
    front: np.ndarray,
    back: np.ndarray,
    mask: np.ndarray,
    along: np.ndarray,
    fingers: list[FingerSpec],
) -> tuple[np.ndarray, np.ndarray]:
    """Alturas de la mano escaladas para que junto a los nudillos midan lo que la raíz del dedo.

    `along` es una rejilla como `front` con los metros desde la muñeca (NaN fuera de la mano).
    Solo adelgaza: una palma que ya es fina se queda como está.
    """
    by_name = {f.name: f for f in fingers}
    four = [by_name[n] for n in FOUR_FINGERS]
    knuckle_al = float(np.mean([f.base_local[0] for f in four]))
    root_half = float(np.mean([f.radius_m for f in four])) * VERTICAL_RATIO * ROOT_FLARE_UP
    target = _KNUCKLE_EXTRA * root_half

    known = mask & np.isfinite(along)
    al = np.where(known, along, -np.inf)
    band = known & (al >= knuckle_al - _KNUCKLE_BAND_M) & (al <= knuckle_al)
    if not band.any():
        return front, back
    ramp = smoothstep(al, _TAPER_START_M, knuckle_al)
    out = []
    for sheet in (front, back):
        thickest = float(np.abs(sheet[band]).max())
        scale = min(1.0, target / thickest) if thickest > 1e-6 else 1.0
        factor = np.where(known, 1.0 + (scale - 1.0) * ramp, 1.0)
        out.append((sheet * factor).astype(np.float32))
    return out[0], out[1]
