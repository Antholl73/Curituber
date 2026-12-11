"""Superficies: infla una máscara 2D en volumen y la convierte en triángulos."""

from __future__ import annotations

import cv2
import numpy as np

_CONTOUR = 0.6  # Opacidad que se toma como borde del personaje
_BACK_RATIO = 0.84  # La espalda abulta algo menos que el frente


def inflate(
    mask: np.ndarray,
    context: np.ndarray,
    depth: np.ndarray,
    *,
    thickness: float,
    relief: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Alturas (frente, espalda) redondeadas; `context` evita pellizcar las uniones internas."""
    # La celda del borde queda a altura 0: ahí se cosen el frente y la espalda.
    edt = np.maximum(0.0, cv2.distanceTransform(context.astype(np.uint8), cv2.DIST_L2, 5) - 1.0)
    radius = max(1.5, float(np.percentile(edt[mask], 95)))
    round_off = np.clip(edt / radius, 0.0, 1.0)
    pill = thickness * np.sqrt(np.maximum(0.0, 1.0 - (1.0 - round_off) ** 2))

    bump = (depth - float(np.median(depth[mask]))) * relief
    taper = np.clip(edt / max(1.5, 0.45 * radius), 0.0, 1.0)
    front = np.maximum(0.0, pill + bump * taper)
    back = -_BACK_RATIO * pill

    rim = edt <= 0.0
    front[rim] = 0.0
    back[rim] = 0.0
    return front.astype(np.float32), back.astype(np.float32)


def local_radius(edt: np.ndarray) -> np.ndarray:
    """Radio, en celdas, del mayor círculo que cabe en la silueta y cubre cada celda."""
    out = edt.astype(np.float32).copy()
    ridge = (edt >= 0.5) & (edt >= cv2.dilate(edt.astype(np.float32), np.ones((3, 3))) - 0.6)
    rows, cols = np.nonzero(ridge)
    # De menor a mayor: donde se solapan dos círculos queda el grande.
    for k in np.argsort(edt[rows, cols]):
        r = float(edt[rows[k], cols[k]])
        cv2.circle(out, (int(cols[k]), int(rows[k])), int(np.ceil(r)), r, -1)
    return cv2.GaussianBlur(np.maximum(out, edt), (0, 0), 1.0)


def contour_offsets(alpha: np.ndarray, fg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Desplazamiento (du, dv) que lleva cada celda del borde al contorno real del dibujo.

    La rejilla es gruesa (~1 cm); sin esto la silueta saldría dentada.
    """
    h, w = alpha.shape
    gh, gw = fg.shape
    solid = (alpha >= _CONTOUR).astype(np.uint8)
    inside = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    signed = cv2.GaussianBlur(inside - outside, (0, 0), 1.5)
    grad_x = cv2.Sobel(signed, cv2.CV_32F, 1, 0, scale=0.125)
    grad_y = cv2.Sobel(signed, cv2.CV_32F, 0, 1, scale=0.125)

    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    step_x, step_y = (w - 1) / max(1, gw - 1), (h - 1) / max(1, gh - 1)
    at = (xx * step_x, yy * step_y)
    gap, gx, gy = (cv2.remap(m, *at, cv2.INTER_LINEAR) for m in (signed, grad_x, grad_y))
    norm = np.hypot(gx, gy)

    rim = fg & (cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    movable = rim & (norm > 0.3) & (np.abs(gap) < 1.5 * max(step_x, step_y))
    push = np.where(movable, -gap / np.maximum(norm, 1e-6) ** 2, 0.0)
    limit = 1.2
    du = np.clip(push * gx / step_x, -limit, limit) * step_x / max(1, w - 1)
    dv = np.clip(push * gy / step_y, -limit, limit) * step_y / max(1, h - 1)
    return du.astype(np.float32), dv.astype(np.float32)


def grid_triangles(mask: np.ndarray) -> np.ndarray:
    """Triángulos (n, 3) en sentido antihorario visto de frente, con índices sobre la máscara."""
    ids = np.full(mask.shape, -1, dtype=np.int64)
    ids[mask] = np.arange(int(mask.sum()))
    tl, tr = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    bl, br = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    corners = np.stack([tl, bl, br, tr], axis=1)
    count = (corners >= 0).sum(axis=1)

    quads = corners[count == 4]
    three = corners[count == 3]
    partial = three[three >= 0].reshape(-1, 3)
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], partial]).astype(np.uint32)


def smooth_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Normales suaves por vértice promediadas por área de triángulo."""
    v0, v1, v2 = (positions[triangles[:, k]] for k in range(3))
    face = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(positions, dtype=np.float32)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.where(length > 1e-9, normals / np.maximum(length, 1e-9), forward).astype(np.float32)
