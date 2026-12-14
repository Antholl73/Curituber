"""Palma de una mano con dedos 3D: corte por el arco de los nudillos y grosor que empalma."""

from __future__ import annotations

import numpy as np

from curituber.avatar.finger_capsules import ROOT_FLARE_UP, VERTICAL_RATIO
from curituber.avatar.hand_rig import FingerSpec
from curituber.avatar.palm_shape import thin_palm, thumb_web_weights, trim_palm
from curituber.avatar.parts import L_ARM
from curituber.retarget.skeleton import CANONICAL_BONES

_WRIST = (0.5, 1.4, 0.0)
_REST = {"leftHand": _WRIST}
# (base, punta) en (along, across) metros desde la muñeca; las bases dibujan un arco.
_FOUR = {
    "Pinky": ((0.073, -0.030), (0.140, -0.040)),
    "Ring": ((0.079, -0.010), (0.155, -0.013)),
    "Middle": ((0.083, 0.010), (0.160, 0.012)),
    "Index": ((0.079, 0.030), (0.150, 0.038)),
}
_RADIUS = 0.009


def _specs() -> list[FingerSpec]:
    def spec(name: str, base: tuple, mid: tuple, tip: tuple, radius: float) -> FingerSpec:
        return FingerSpec(name, base, mid, tip, radius, (0, 0), (0, 0), (0, 0))

    out = [
        spec(n, b, ((b[0] + t[0]) / 2, (b[1] + t[1]) / 2), t, _RADIUS)
        for n, (b, t) in _FOUR.items()
    ]
    out.append(spec("Thumb", (0.02, 0.045), (0.05, 0.065), (0.08, 0.08), 0.011))
    return out


def _hand_grid(cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rejilla que cubre la mano: (máscara, along, across) por celda."""
    al, ac = np.meshgrid(np.arange(-0.05, 0.13, cell), np.arange(-0.05, 0.06, cell))
    return np.ones(al.shape, dtype=bool), al, ac


def test_palm_thins_towards_the_knuckles_to_the_finger_root() -> None:
    mask, al, _ = _hand_grid(0.004)
    front = np.full(mask.shape, 0.03, dtype=np.float32)
    back = np.full(mask.shape, -0.025, dtype=np.float32)
    new_front, new_back = thin_palm(front, back, mask, al, _specs())

    knuckle_al = np.mean([b[0] for b, _ in _FOUR.values()])
    root = 1.08 * _RADIUS * VERTICAL_RATIO * ROOT_FLARE_UP
    # En la línea de nudillos la palma abulta lo que la raíz del dedo, por delante y por detrás.
    at_knuckles = np.abs(al - knuckle_al) <= 0.002
    assert np.allclose(new_front[at_knuckles], root, rtol=0.03)
    assert np.allclose(new_back[at_knuckles], -root, rtol=0.03)
    # Antes de la muñeca, en el antebrazo, no cambia nada; y nunca engorda.
    assert np.array_equal(new_front[al < -0.015], front[al < -0.015])
    assert np.all(new_front <= front) and np.all(new_back >= back)
    # De la muñeca a los nudillos adelgaza poco a poco, sin saltos.
    row = new_front[0, (al[0] > -0.015) & (al[0] < knuckle_al)]
    assert np.all(np.diff(row) <= 0.0)

    # Una palma que ya es tan fina como los dedos se queda igual.
    thin = np.full(mask.shape, 0.5 * root, dtype=np.float32)
    same_front, _ = thin_palm(thin, -thin, mask, al, _specs())
    assert np.array_equal(same_front, thin)


def test_palm_cut_follows_the_knuckle_arc_instead_of_the_cell_steps() -> None:
    cell = 0.0075
    mask, al, ac = _hand_grid(cell)
    # Rejilla girada respecto a la mano, como pasa al enderezar un brazo inclinado.
    turn = np.radians(20.0)
    al, ac = al * np.cos(turn) - ac * np.sin(turn), al * np.sin(turn) + ac * np.cos(turn)
    posed = np.stack([_WRIST[0] + al[mask], _WRIST[1] + ac[mask]], axis=1)
    ones = np.ones(len(posed))
    trimmed, shift = trim_palm(
        mask, posed, 2.4 * ones, 0.04 * ones, L_ARM, _REST, _specs(), cell_m=cell
    )

    arc_ac = np.array([b[1] for b, _ in _FOUR.values()])
    arc_al = np.array([b[0] for b, _ in _FOUR.values()]) + 0.012
    arc = np.interp(ac, arc_ac, arc_al)
    between = (ac > arc_ac[0]) & (ac < arc_ac[-1])
    # Lo que queda está por dentro del arco y lo que pasa de él se recorta.
    assert np.all(al[trimmed & between] <= arc[trimmed & between] + 1e-9)
    assert not np.any(trimmed & between & (al > arc + 1e-9))

    moved = np.hypot(shift[..., 0], shift[..., 1])
    snapped = trimmed & between & (moved > 0.0)
    assert snapped.sum() >= 6  # Todo el borde entre meñique e índice
    # Cada celda del borde cae justo sobre el arco, y ninguna viaja más de celda y media.
    assert np.allclose((al + shift[..., 0])[snapped], arc[snapped], atol=1e-6)
    assert moved.max() <= 1.5 * cell + 1e-9
    assert not np.any(moved[~trimmed])


def _trim_points(points: list[np.ndarray]) -> np.ndarray:
    """Qué puntos sueltos `(along, across)` de la mano quedan tras el recorte."""
    mask = np.zeros((1, len(points)), dtype=bool)
    mask[:] = True
    posed = np.array(points) + _WRIST[:2]
    ones = np.ones(len(points))
    trimmed, _ = trim_palm(
        mask, posed, 2.4 * ones, 0.04 * ones, L_ARM, _REST, _specs(), cell_m=0.0075
    )
    return trimmed[0]


def test_thumb_web_hangs_from_the_thumb_knuckle_not_from_its_base() -> None:
    """La membrana pulgar-índice llega hasta el nudillo del pulgar, como en una mano real.

    Antes el corte iba del índice a la base del pulgar y dejaba una muesca honda entre los dos.
    """
    thumb = {f.name: f for f in _specs()}["Thumb"]
    base, mid, tip = (np.array(p) for p in (thumb.base_local, thumb.mid_local, thumb.tip_local))
    index_base = np.array(_FOUR["Index"][0])
    along_meta = (mid - base) / np.hypot(*(mid - base))
    toward_index = np.array([along_meta[1], -along_meta[0]])  # En esta mano, el índice va ahí
    halfway = 0.5 * (base + mid)
    kept = _trim_points(
        [
            0.5 * (index_base + mid) - (0.004, 0.0),  # Membrana, cerca del nudillo del pulgar
            halfway + 0.006 * toward_index,  # Carne de la palma junto al metacarpo
            halfway - 0.006 * toward_index,  # Mitad exterior del metacarpo: la tapa la cápsula
            0.5 * (mid + tip),  # Parte suelta del pulgar
        ]
    )
    assert kept.tolist() == [True, True, False, False]


def test_thumb_web_stretches_with_the_thumb() -> None:
    """Junto al nudillo del pulgar la membrana pesa en su hueso; lejos de él, solo en la mano."""
    thumb = {f.name: f for f in _specs()}["Thumb"]
    mid = np.array(thumb.mid_local)
    points = np.array(
        [
            mid + (0.010, -0.010),  # Membrana pegada al nudillo del pulgar
            _FOUR["Index"][0],  # Nudillo del índice
            _FOUR["Pinky"][0],  # Nudillo del meñique
            (0.0, 0.0),  # Muñeca
        ]
    )
    arm = [CANONICAL_BONES.index(f"left{b}") for b in ("UpperArm", "LowerArm", "Hand", "Fingers")]
    joints = np.tile(np.array(arm, dtype=np.uint16), (len(points), 1))
    weights = np.tile(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), (len(points), 1))
    new_joints, new_weights = thumb_web_weights(
        points + _WRIST[:2], joints, weights, L_ARM, _REST, _specs()
    )
    assert np.all(new_joints[:, 3] == CANONICAL_BONES.index("leftThumb"))
    assert new_weights[0, 3] > 0.6
    assert np.all(new_weights[1:, 3] == 0.0)
    assert np.allclose(new_weights.sum(axis=1), 1.0)
