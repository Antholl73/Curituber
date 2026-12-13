"""Proporciones del personaje: combina la pose detectada con la silueta como respaldo."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from curituber.avatar.pose_points import CHIN_LANDMARK, MIN_CONFIDENCE
from curituber.avatar.silhouette import (
    Point,
    SilhouetteGuess,
    detect_leg_split,
    guess_from_silhouette,
    head_top_above,
    snap_to_silhouette,
)
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

AVATAR_HEIGHT_M = 1.70
_BUST_BASE_M = 0.86  # Altura a la que se apoya un personaje de solo torso

LEFT_ARM_LIMB, RIGHT_ARM_LIMB = "left_arm", "right_arm"
LEFT_LEG_LIMB, RIGHT_LEG_LIMB = "left_leg", "right_leg"

_MIRROR_PAIRS = (
    (LEFT_EYE, RIGHT_EYE),
    (LEFT_EAR, RIGHT_EAR),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_ELBOW, RIGHT_ELBOW),
    (LEFT_WRIST, RIGHT_WRIST),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_KNEE, RIGHT_KNEE),
    (LEFT_ANKLE, RIGHT_ANKLE),
)


@dataclass(frozen=True)
class CharacterLayout:
    """Anclajes 2D normalizados [0..1] y escala métrica 3D de un personaje."""

    is_full_body: bool
    meter_per_norm_y: float  # Altura normalizada 1.0 -> metros en el avatar
    aspect_w_over_h: float
    world_offset_y: float  # Y en metros para y_norm == bottom_y

    center_x: float
    head_top_y: float
    chin_y: float
    neck_y: float
    hip_y: float
    bottom_y: float
    nose_xy: Point
    eye_l_xy: Point
    eye_r_xy: Point
    mouth_y: float

    sh_l: Point
    sh_r: Point
    el_l: Point
    el_r: Point
    wr_l: Point
    wr_r: Point
    hip_l: Point
    hip_r: Point
    kn_l: Point
    kn_r: Point
    an_l: Point
    an_r: Point

    # Extremidades localizadas de verdad; las demás se quedan pegadas al tronco.
    limbs: frozenset[str] = frozenset()

    def to_world_xy(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        """Convierte (x, y) [0..1] de imagen a (x_gl, y_gl) metros centrado en center_x."""
        wx = (x_norm - self.center_x) * self.aspect_w_over_h * self.meter_per_norm_y
        wy = self.world_offset_y + (self.bottom_y - y_norm) * self.meter_per_norm_y
        return wx, wy

    def to_image_uv(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inversa de `to_world_xy`: de metros a (x, y) [0..1] de la imagen."""
        u = self.center_x + x / (self.aspect_w_over_h * self.meter_per_norm_y)
        v = self.bottom_y - (y - self.world_offset_y) / self.meter_per_norm_y
        return u, v

    def length_m(self, a: Point, b: Point) -> float:
        """Distancia en metros entre dos puntos normalizados de la imagen."""
        return _span(a, b, self.aspect_w_over_h) * self.meter_per_norm_y


def _span(a: Point, b: Point, aspect: float) -> float:
    return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1])


def _midpoint(a: Point, b: Point) -> Point:
    return 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])


def _seen_points(alpha: np.ndarray, keypoints: np.ndarray | None) -> dict[int, Point]:
    """Puntos fiables de la pose, con el lado izquierdo siempre a la derecha de la imagen."""
    if keypoints is None:
        return {}
    seen = {
        idx: snap_to_silhouette(alpha, float(x), float(y))
        for idx, (x, y, conf) in enumerate(keypoints)
        if conf >= MIN_CONFIDENCE
    }
    if LEFT_SHOULDER not in seen or RIGHT_SHOULDER not in seen:
        return {}
    if seen[LEFT_SHOULDER][0] < seen[RIGHT_SHOULDER][0]:
        # Personaje de espaldas: se gira el cuerpo entero, no solo los hombros.
        swap = {a: b for pair in _MIRROR_PAIRS for a, b in (pair, pair[::-1])}
        seen = {swap.get(idx, idx): point for idx, point in seen.items()}
    return seen


def _fill_arm(
    seen: dict[int, Point],
    shoulder: Point,
    elbow_idx: int,
    wrist_idx: int,
    side: float,
    unit: Point,
) -> tuple[Point, Point]:
    """Codo y muñeca detectados o, si faltan, un brazo caído con proporción humana."""
    elbow = seen.get(elbow_idx, (shoulder[0] + side * 0.18 * unit[0], shoulder[1] + 0.85 * unit[1]))
    wrist = seen.get(wrist_idx)
    if wrist is None:
        wrist = (
            elbow[0] + 0.9 * (elbow[0] - shoulder[0]),
            elbow[1] + 0.9 * (elbow[1] - shoulder[1]),
        )
    return elbow, wrist


def _keep_leg_below_hip(
    hip: Point, knee: Point, ankle: Point, bottom_y: float
) -> tuple[Point, Point]:
    """Evita piernas invertidas cuando RTMPose sube una rodilla por encima de la cadera.

    La rodilla se baja a un 45 % del tramo cadera→tobillo y el tobillo, justo bajo la rodilla.
    """
    if knee[1] < hip[1] + 0.015:
        knee = (knee[0], min(bottom_y - 0.02, hip[1] + 0.45 * max(0.03, ankle[1] - hip[1])))
    if ankle[1] < knee[1] + 0.015:
        ankle = (ankle[0], min(bottom_y - 0.005, knee[1] + 0.02))
    return knee, ankle


def _shows_legs(alpha: np.ndarray, seen: dict[int, Point], guess: SilhouetteGuess) -> bool:
    if not seen:
        return guess.is_full_body
    if LEFT_KNEE in seen and RIGHT_KNEE in seen:
        return any(i in seen for i in (LEFT_ANKLE, RIGHT_ANKLE))
    if LEFT_HIP not in seen or RIGHT_HIP not in seen:
        return False
    hip_x, hip_y = _midpoint(seen[LEFT_HIP], seen[RIGHT_HIP])
    has_room = guess.bottom_y - hip_y >= 0.25
    return has_room and detect_leg_split(alpha, hip_y, guess.bottom_y - 0.04, hip_x)


def _located_limbs(seen: dict[int, Point], full: bool) -> frozenset[str]:
    limbs = {
        LEFT_ARM_LIMB: LEFT_ELBOW in seen,
        RIGHT_ARM_LIMB: RIGHT_ELBOW in seen,
        LEFT_LEG_LIMB: bool(seen) and full,
        RIGHT_LEG_LIMB: bool(seen) and full,
    }
    return frozenset(name for name, found in limbs.items() if found)


def _detect_chin_from_depth(
    alpha: np.ndarray,
    depth: np.ndarray | None,
    nose_x: float,
    nose_y: float,
    sh_y: float,
) -> float | None:
    """Detecta la caída de profundidad bajo el mentón en una vista frontal."""
    if depth is None or sh_y - nose_y < 0.03:
        return None
    h, w = depth.shape[:2]
    r0 = int(np.clip(round((nose_y + 0.25 * (sh_y - nose_y)) * h), 0, h - 1))
    r1 = int(np.clip(round(sh_y * h), r0 + 4, h))
    cx = int(np.clip(round(nose_x * w), 0, w - 1))
    half = max(2, int(round(0.03 * w)))
    strip = depth[r0:r1, max(0, cx - half) : min(w, cx + half + 1)]
    mask = alpha[r0:r1, max(0, cx - half) : min(w, cx + half + 1)] > 0.35
    if strip.size == 0 or not mask.any():
        return None
    profile = np.array(
        [
            float(np.median(strip[i][mask[i]])) if mask[i].any() else np.nan
            for i in range(len(strip))
        ],
        dtype=np.float32,
    )
    valid = np.flatnonzero(np.isfinite(profile))
    if len(valid) < 6:
        return None
    profile = np.interp(np.arange(len(profile)), valid, profile[valid])
    step = max(2, len(profile) // 8)
    drops = profile[:-step] - profile[step:]
    best = int(np.argmax(drops))
    if float(drops[best]) < 0.06:
        return None
    return float((r0 + best + step * 0.4) / max(1, h - 1))


def infer_character_layout(
    alpha: np.ndarray,
    pose_keypoints: np.ndarray | None,
    *,
    depth: np.ndarray | None = None,
) -> CharacterLayout:
    """Extrae los anclajes anatómicos y la escala con que el personaje mide 1.70 m de pie."""
    h, w = alpha.shape
    aspect = float(w) / float(max(1, h))
    guess = guess_from_silhouette(alpha)
    seen = _seen_points(alpha, pose_keypoints)
    full = _shows_legs(alpha, seen, guess)

    sh_l = seen.get(LEFT_SHOULDER, guess.sh_l)
    sh_r = seen.get(RIGHT_SHOULDER, guess.sh_r)
    center_x, sh_y = _midpoint(sh_l, sh_r)
    # Ancho de hombros como unidad, en fracción de ancho y de alto de la imagen.
    unit_x = max(0.06, abs(sh_l[0] - sh_r[0]))
    unit = (unit_x, unit_x * aspect)

    neck_guess = min(guess.neck_y, sh_y)
    nose = seen.get(NOSE, (center_x, neck_guess - 0.42 * max(0.05, neck_guess - guess.top_y)))
    head_top = min(head_top_above(alpha, *nose), nose[1] - 0.02) if seen else guess.top_y
    span_face = max(0.02, sh_y - nose[1])
    if CHIN_LANDMARK in seen:
        chin_y = float(np.clip(seen[CHIN_LANDMARK][1], nose[1] + 0.25 * span_face, sh_y - 0.006))
        neck_y = float(np.clip(chin_y + 0.35 * max(0.0, sh_y - chin_y), chin_y, sh_y))
    else:
        depth_chin = _detect_chin_from_depth(alpha, depth, nose[0], nose[1], sh_y) if seen else None
        if depth_chin is not None:
            chin_y = float(np.clip(depth_chin, nose[1] + 0.35 * span_face, sh_y - 0.008))
            neck_y = float(np.clip(chin_y + 0.35 * max(0.0, sh_y - chin_y), chin_y, sh_y))
        elif seen:
            chin_y = float(
                np.clip(sh_y - 0.30 * span_face, nose[1] + 0.35 * span_face, sh_y - 0.008)
            )
            neck_y = float(np.clip(sh_y - 0.14 * span_face, chin_y, sh_y))
        else:
            neck_y = float(np.clip(neck_guess, head_top + 0.04, max(head_top + 0.04, sh_y)))
            chin_y = float(np.clip(neck_y - 0.015, nose[1] + 0.015, neck_y))
    head_h = max(0.05, chin_y - head_top)
    eye_dx, eye_y = 0.16 * unit[0], nose[1] - 0.12 * head_h

    hip_fallback_y = guess.hip_y
    if LEFT_HIP in seen or RIGHT_HIP in seen:
        hip_fallback_y = seen[LEFT_HIP][1] if LEFT_HIP in seen else seen[RIGHT_HIP][1]
    elif LEFT_KNEE in seen or RIGHT_KNEE in seen:
        kn_ys = [seen[i][1] for i in (LEFT_KNEE, RIGHT_KNEE) if i in seen]
        kn_avg = sum(kn_ys) / len(kn_ys)
        if kn_avg > sh_y + 0.08:
            hip_fallback_y = sh_y + 0.65 * (kn_avg - sh_y)
    hip_l = seen.get(LEFT_HIP, (center_x + 0.32 * unit[0], hip_fallback_y))
    hip_r = seen.get(RIGHT_HIP, (center_x - 0.32 * unit[0], hip_fallback_y))
    _, hip_y = _midpoint(hip_l, hip_r)
    hip_y = max(hip_y, sh_y + 0.04)

    el_l, wr_l = _fill_arm(seen, sh_l, LEFT_ELBOW, LEFT_WRIST, 1.0, unit)
    el_r, wr_r = _fill_arm(seen, sh_r, RIGHT_ELBOW, RIGHT_WRIST, -1.0, unit)
    drop = max(0.04, guess.bottom_y - hip_y)
    kn_l = seen.get(LEFT_KNEE, (hip_l[0], hip_y + 0.50 * drop))
    kn_r = seen.get(RIGHT_KNEE, (hip_r[0], hip_y + 0.50 * drop))
    an_l = seen.get(LEFT_ANKLE, (kn_l[0], hip_y + 0.93 * drop))
    an_r = seen.get(RIGHT_ANKLE, (kn_r[0], hip_y + 0.93 * drop))
    if full:
        kn_l, an_l = _keep_leg_below_hip(hip_l, kn_l, an_l, guess.bottom_y)
        kn_r, an_r = _keep_leg_below_hip(hip_r, kn_r, an_r, guess.bottom_y)
        # Altura erguida: aunque en la imagen esté agachado, el avatar se pone de pie.
        thigh = max(_span(hip_l, kn_l, aspect), _span(hip_r, kn_r, aspect))
        shin = max(_span(kn_l, an_l, aspect), _span(kn_r, an_r, aspect))
        foot = float(np.clip(guess.bottom_y - max(an_l[1], an_r[1]), 0.02, 0.5 * max(0.05, shin)))
        legs = thigh + shin + foot
        meters = AVATAR_HEIGHT_M / max(0.15, legs + hip_y - head_top)
        offset = (legs - (guess.bottom_y - hip_y)) * meters
    else:
        meters = _BUST_BASE_M / max(0.15, guess.bottom_y - head_top)
        offset = _BUST_BASE_M

    return CharacterLayout(
        is_full_body=full,
        meter_per_norm_y=meters,
        aspect_w_over_h=aspect,
        world_offset_y=offset,
        center_x=center_x,
        head_top_y=head_top,
        chin_y=chin_y,
        neck_y=neck_y,
        hip_y=hip_y,
        bottom_y=guess.bottom_y,
        nose_xy=nose,
        eye_l_xy=seen.get(LEFT_EYE, (nose[0] + eye_dx, eye_y)),
        eye_r_xy=seen.get(RIGHT_EYE, (nose[0] - eye_dx, eye_y)),
        mouth_y=min(chin_y, nose[1] + 0.16 * head_h),
        sh_l=sh_l,
        sh_r=sh_r,
        el_l=el_l,
        el_r=el_r,
        wr_l=wr_l,
        wr_r=wr_r,
        hip_l=hip_l,
        hip_r=hip_r,
        kn_l=kn_l,
        kn_r=kn_r,
        an_l=an_l,
        an_r=an_r,
        limbs=_located_limbs(seen, full),
    )
