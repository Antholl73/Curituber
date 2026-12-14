"""Lleva cada parte a la pose T y reparte sus vértices entre los huesos."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.parts import L_ARM, L_LEG, R_ARM, R_LEG
from curituber.avatar.rest_skeleton import Joint
from curituber.core.math3d import smoothstep
from curituber.retarget.skeleton import CANONICAL_BONES

_BLEND = 0.18  # Semiancho de la mezcla en codos y rodillas, en fracción de hueso
_MAX_STRETCH = 1.6  # Un hueso muy corto por perspectiva no estira más su textura
_FINGER_START = 2.45
_FINGER_REACH_M = 0.14  # Más lejos del hueso ya no son dedos, sino un objeto en la mano
_JOINT_INDEX = {name: i for i, name in enumerate(CANONICAL_BONES)}


@dataclass(frozen=True)
class PosedPart:
    """Vértices de una parte ya en pose T, con su influencia por hueso."""

    xy: np.ndarray  # (n, 2) float32
    joints: np.ndarray  # (n, 4) uint16
    weights: np.ndarray  # (n, 4) float32


@dataclass(frozen=True)
class _Limb:
    source: tuple[tuple[float, float], ...]  # Articulaciones en la imagen (metros)
    target: tuple[tuple[float, float], ...]  # Articulaciones en pose T
    bones: tuple[str, str, str, str]


def _influences(bones: tuple[str, ...], weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empaqueta (n, k<=4) pesos en el formato JOINTS_0/WEIGHTS_0 de glTF."""
    n, k = weights.shape
    joints = np.zeros((n, 4), dtype=np.uint16)
    packed = np.zeros((n, 4), dtype=np.float32)
    joints[:, :k] = [_JOINT_INDEX[b] for b in bones]
    packed[:, :k] = weights / np.maximum(1e-6, weights.sum(axis=1, keepdims=True))
    return joints, packed


def _find_limb(part: int, layout: CharacterLayout, rest: dict[str, Joint]) -> _Limb:
    prefix, points, names = {
        L_ARM: ("left", ("sh_l", "el_l", "wr_l"), ("UpperArm", "LowerArm", "Hand", "Fingers")),
        R_ARM: ("right", ("sh_r", "el_r", "wr_r"), ("UpperArm", "LowerArm", "Hand", "Fingers")),
        L_LEG: ("left", ("hip_l", "kn_l", "an_l"), ("UpperLeg", "LowerLeg", "Foot", "Foot")),
        R_LEG: ("right", ("hip_r", "kn_r", "an_r"), ("UpperLeg", "LowerLeg", "Foot", "Foot")),
    }[part]
    bones = tuple(prefix + name for name in names)
    return _Limb(
        source=tuple(layout.to_world_xy(*getattr(layout, p)) for p in points),
        target=tuple(rest[b][:2] for b in bones[:3]),
        bones=bones,
    )


def _carry_segment(
    xy: np.ndarray,
    src: tuple[np.ndarray, np.ndarray],
    dst: tuple[np.ndarray, np.ndarray],
    origin: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Gira un hueso de la imagen hasta su sitio en pose T, estirándolo solo a lo largo."""
    along_src, along_dst = src[1] - src[0], dst[1] - dst[0]
    len_src = max(1e-3, float(np.hypot(*along_src)))
    len_dst = max(1e-3, float(np.hypot(*along_dst)))
    dir_src, dir_dst = along_src / len_src, along_dst / len_dst
    start, end = origin if origin is not None else (src[0], dst[0])
    stretch = 1.0 if origin is not None else min(_MAX_STRETCH, len_dst / len_src)
    rel = xy - start
    along = rel @ dir_src * stretch
    across = rel @ np.array([-dir_src[1], dir_src[0]])
    return end + along[:, None] * dir_dst + across[:, None] * np.array([-dir_dst[1], dir_dst[0]])


def pose_limb(
    part: int,
    xy: np.ndarray,
    progress: np.ndarray,
    reach_m: np.ndarray,
    layout: CharacterLayout,
    rest: dict[str, Joint],
    *,
    has_finger_capsules: bool = False,
) -> PosedPart:
    """Endereza un brazo o una pierna; lo que sujeta la mano viaja rígido con ella."""
    limb = _find_limb(part, layout, rest)
    a, b, c = (np.asarray(p, dtype=np.float64) for p in limb.source)
    ta, tb, tc = (np.asarray(p, dtype=np.float64) for p in limb.target)

    past_mid = smoothstep(progress, 1.0 - _BLEND, 1.0 + _BLEND)
    past_end = smoothstep(progress, 2.0 - _BLEND, 2.0 + _BLEND)
    weights = np.stack([1.0 - past_mid, past_mid * (1.0 - past_end), past_mid * past_end], axis=1)
    posed = (
        weights[:, :1] * _carry_segment(xy, (a, b), (ta, tb))
        + weights[:, 1:2] * _carry_segment(xy, (b, c), (tb, tc))
        + weights[:, 2:] * _carry_segment(xy, (b, c), (tb, tc), origin=(c, tc))
    )

    # Cuando hay cápsulas individuales de dedos, la palma debe quedar rígida en `Hand`.
    if part in (L_ARM, R_ARM) and not has_finger_capsules:
        fingers = smoothstep(progress, _FINGER_START, 2.8) * (reach_m < _FINGER_REACH_M)
    else:
        fingers = np.zeros_like(progress)
    spread = np.column_stack(
        [weights[:, 0], weights[:, 1], weights[:, 2] * (1.0 - fingers), weights[:, 2] * fingers]
    )
    joints, packed = _influences(limb.bones, spread)
    return PosedPart(posed.astype(np.float32), joints, packed)


def hand_pronation_angle(
    part: int,
    xy: np.ndarray,
    progress: np.ndarray,
    reach_m: np.ndarray,
    rest: dict[str, Joint],
) -> float:
    """Ángulo de pronación (+90° en X) si la mano viene con la palma al frente (+Z).

    En pose T estándar la palma mira hacia abajo (-Y) y el pulgar hacia delante (+Z).
    Una mano abierta vista de frente tiene el pulgar arriba (+Y) y la palma en +Z; girarla
    +90° alrededor de +X la alinea con el retargeter sin tocar manos ya de canto (-Y).
    """
    if part not in (L_ARM, R_ARM):
        return 0.0
    prefix = "left" if part == L_ARM else "right"
    wrist_y = rest[f"{prefix}Hand"][1]
    across = xy[:, 1] - wrist_y
    near_bone = reach_m < _FINGER_REACH_M

    wrist = (progress >= 1.75) & (progress <= 2.05) & near_bone
    prox = (progress > 2.02) & (progress <= 2.65) & near_bone
    hand = (progress > 2.02) & near_bone
    if int(wrist.sum()) < 6 or int(prox.sum()) < 12 or int(hand.sum()) < 16:
        return 0.0

    wrist_top = float(across[wrist].max())
    wrist_w = wrist_top - float(across[wrist].min())
    if wrist_w < 0.02:
        return 0.0

    hand_w = float(across[hand].max() - across[hand].min())
    prox_up = float(across[prox].max())
    prox_dn = float(-across[prox].min())
    if (
        hand_w >= 1.25 * wrist_w
        and prox_up > wrist_top + 0.10 * wrist_w
        and prox_up >= prox_dn - 0.05 * wrist_w
    ):
        return math.pi * 0.5
    return 0.0


def pronate_arm(
    positions: np.ndarray,
    normals: np.ndarray,
    progress: np.ndarray,
    center_y: float,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Prona antebrazo y mano suavemente alrededor de +X (0° en codo, `angle` en muñeca/mano)."""
    if abs(angle) < 1e-4:
        return positions, normals
    theta = angle * smoothstep(progress, 1.0, 2.0)
    ca = np.cos(theta).astype(np.float32)
    sa = np.sin(theta).astype(np.float32)

    pos = positions.copy()
    dy, dz = pos[:, 1] - center_y, pos[:, 2]
    pos[:, 1] = center_y + dy * ca - dz * sa
    pos[:, 2] = dy * sa + dz * ca

    nrm = normals.copy()
    ny, nz = nrm[:, 1], nrm[:, 2]
    nrm[:, 1] = ny * ca - nz * sa
    nrm[:, 2] = ny * sa + nz * ca
    return pos, nrm


def _estimate_neck_half_width(
    posed: np.ndarray,
    y_lo: float,
    y_hi: float,
    sh_half: float,
) -> float:
    """Estima el semiancho real del cuello en la banda `[y_lo, y_hi]` acotado anatómicamente."""
    lo_lim, hi_lim = 0.28 * sh_half, 0.44 * sh_half
    ys = posed[:, 1]
    xs = np.abs(posed[:, 0])
    narrowest: float | None = None
    for y_c in np.linspace(y_lo, max(y_lo + 0.005, y_hi), 5):
        band = np.abs(ys - y_c) <= 0.010
        if int(band.sum()) >= 6:
            w = float(np.percentile(xs[band], 95))
            narrowest = w if narrowest is None else min(narrowest, w)
    if narrowest is None:
        return 0.36 * sh_half
    return float(np.clip(narrowest, lo_lim, hi_lim))


def pose_trunk(
    part: int,
    xy: np.ndarray,
    layout: CharacterLayout,
    rest: dict[str, Joint],
) -> PosedPart:
    """Endereza torso y cabeza sobre el eje del avatar y los reparte por la columna."""
    sh_y = rest["leftUpperArm"][1]
    hip_y = rest["hips"][1]
    hip_lean = layout.to_world_xy(0.5 * (layout.hip_l[0] + layout.hip_r[0]), 0.0)[0]
    posed = xy.copy()
    y = posed[:, 1]
    posed[:, 0] -= hip_lean * np.clip((sh_y - y) / max(0.05, sh_y - hip_y), 0.0, 1.0)

    spine, chest, neck = rest["spine"][1], rest["chest"][1], rest["neck"][1]
    chin = layout.to_world_xy(0.0, layout.chin_y)[1]
    n = len(y)
    joints = np.zeros((n, 4), dtype=np.uint16)
    packed = np.zeros((n, 4), dtype=np.float32)

    upper = y >= chest
    if np.any(~upper):
        yu = y[~upper]
        to_spine = smoothstep(yu, hip_y, spine)
        to_chest = smoothstep(yu, spine, chest)
        w_low = np.stack([1.0 - to_spine, to_spine * (1.0 - to_chest), to_chest], axis=1)
        j_low, p_low = _influences(("hips", "spine", "chest"), w_low)
        joints[~upper], packed[~upper] = j_low, p_low
    if np.any(upper):
        yu = y[upper]
        xu = np.abs(posed[upper, 0])
        sh_half = max(0.08, abs(rest["leftUpperArm"][0]))
        neck_span = max(0.025, chin - sh_y)
        # Base del cuello siempre sobre la línea de hombros; nunca arrastra clavículas ni trapecios.
        neck_lo = max(chest, sh_y + min(0.018, 0.25 * neck_span), neck - 0.028)
        neck_hi = max(neck_lo + min(0.018, 0.30 * neck_span), neck + 0.004)
        chin_y = max(chin, neck_hi + 0.008)

        neck_half = _estimate_neck_half_width(posed, neck_lo, chin_y, sh_half)
        to_neck_y = smoothstep(yu, neck_lo, neck_hi)
        # Debajo del mentón solo gira la columna estrecha del cuello; hombros/trapecios quedan en
        # pecho.
        in_neck_x = 1.0 - smoothstep(xu, neck_half * 0.90, neck_half * 1.25 + 0.015)
        # La cara entera, mentón incluido, va rígida con la cabeza. En la columna del cuello el
        # paso a cabeza se reparte por todo su largo (al menos 4 cm) y termina justo bajo el
        # mentón: así la barbilla no arrastra el cuello ni el cuello tira de la barbilla.
        head_lo = chin_y - 0.004
        ramp = max(0.04, 0.9 * (head_lo - neck_hi))
        head_in = smoothstep(yu, max(neck_lo, head_lo - ramp), head_lo)
        # Fuera de la columna (melenas, hombreras, cuellos altos de ropa) el paso sigue siendo
        # suave y sube hasta un poco por encima del mentón: un corte brusco ahí estira el pelo
        # o levanta la ropa al girar. La mezcla entre ambos es más ancha que la del cuello para
        # que el pelo de detrás no se rasgue.
        head_hi = max(chin_y + min(0.022, 0.35 * neck_span), rest["head"][1] + 0.012)
        head_out = smoothstep(yu, chin_y - 0.012, head_hi)
        in_head_x = 1.0 - smoothstep(xu, neck_half * 0.90, neck_half * 1.6 + 0.02)
        to_head = head_out + (head_in - head_out) * in_head_x
        to_neck = np.maximum(to_neck_y * in_neck_x, to_head)
        w_hi = np.stack(
            [1.0 - to_neck, to_neck * (1.0 - to_head), to_neck * to_head],
            axis=1,
        )
        j_hi, p_hi = _influences(("chest", "neck", "head"), w_hi)
        joints[upper], packed[upper] = j_hi, p_hi
    return PosedPart(posed.astype(np.float32), joints, packed)
