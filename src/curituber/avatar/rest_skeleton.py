"""Esqueleto de reposo (pose T) ajustado a las proporciones del personaje."""

from __future__ import annotations

from curituber.avatar.landmarks import CharacterLayout

Joint = tuple[float, float, float]
_HAND_M = 0.075


def _longest(layout: CharacterLayout, left: tuple, right: tuple, low: float, high: float) -> float:
    """El lado más largo manda: el otro suele verse corto por perspectiva."""
    return min(high, max(low, layout.length_m(*left), layout.length_m(*right)))


def _arm_joints(prefix: str, side: float, x0: float, y: float, upper: float, lower: float) -> dict:
    wx = side * (x0 + upper + lower)
    fx = side * (x0 + upper + lower + _HAND_M)
    return {
        f"{prefix}Shoulder": (side * x0 * 0.32, y, 0.0),
        f"{prefix}UpperArm": (side * x0, y, 0.0),
        f"{prefix}LowerArm": (side * (x0 + upper), y, 0.0),
        f"{prefix}Hand": (wx, y, 0.0),
        f"{prefix}Fingers": (fx, y, 0.0),
        f"{prefix}Thumb": (wx + side * 0.025, y, 0.038),
        f"{prefix}ThumbTip": (wx + side * 0.052, y, 0.056),
        f"{prefix}Index": (fx, y, 0.028),
        f"{prefix}IndexTip": (fx + side * 0.038, y, 0.028),
        f"{prefix}Middle": (fx + side * 0.005, y, 0.009),
        f"{prefix}MiddleTip": (fx + side * 0.046, y, 0.009),
        f"{prefix}Ring": (fx, y, -0.009),
        f"{prefix}RingTip": (fx + side * 0.038, y, -0.009),
        f"{prefix}Pinky": (fx - side * 0.005, y, -0.027),
        f"{prefix}PinkyTip": (fx + side * 0.028, y, -0.027),
    }


def _leg_joints(prefix: str, x: float, hip_y: float, thigh: float, shin: float) -> dict:
    return {
        f"{prefix}UpperLeg": (x, hip_y, 0.0),
        f"{prefix}LowerLeg": (x, hip_y - thigh, 0.0),
        f"{prefix}Foot": (x, max(0.02, hip_y - thigh - shin), 0.0),
    }


def fit_rest_skeleton(layout: CharacterLayout) -> dict[str, Joint]:
    """Coloca los huesos canónicos en metros, con el tronco recto y los brazos en cruz."""
    point = layout.to_world_xy
    hip_y = point(0.0, layout.hip_y)[1]
    sh_y = 0.5 * (point(*layout.sh_l)[1] + point(*layout.sh_r)[1])
    neck_y = point(0.0, layout.neck_y)[1]
    chin_y = point(0.0, layout.chin_y)[1]
    top_y = point(0.0, layout.head_top_y)[1]
    eye_l, eye_r = point(*layout.eye_l_xy), point(*layout.eye_r_xy)
    head_y = max(chin_y, neck_y + 0.03)
    head_y = min(head_y, neck_y + 0.45 * max(0.10, top_y - neck_y))

    half_shoulders = max(0.09, 0.5 * layout.length_m(layout.sh_l, layout.sh_r))
    upper = _longest(layout, (layout.sh_l, layout.el_l), (layout.sh_r, layout.el_r), 0.11, 0.42)
    lower = _longest(layout, (layout.el_l, layout.wr_l), (layout.el_r, layout.wr_r), 0.11, 0.42)

    thigh, shin, half_hips = 0.40, 0.41, 0.10
    if layout.is_full_body:
        thighs = (layout.hip_l, layout.kn_l), (layout.hip_r, layout.kn_r)
        shins = (layout.kn_l, layout.an_l), (layout.kn_r, layout.an_r)
        thigh = _longest(layout, *thighs, 0.12, 0.9)
        shin = _longest(layout, *shins, 0.12, 0.9)
        half_hips = max(0.06, 0.5 * layout.length_m(layout.hip_l, layout.hip_r))

    return {
        "hips": (0.0, hip_y, 0.0),
        "spine": (0.0, hip_y + 0.42 * (sh_y - hip_y), 0.0),
        "chest": (0.0, hip_y + 0.78 * (sh_y - hip_y), 0.0),
        "neck": (0.0, neck_y, 0.0),
        "head": (0.0, head_y, 0.0),
        "jaw": (0.0, point(0.0, layout.mouth_y)[1], 0.06),
        "eyeL": (*eye_l, 0.08),
        "eyeR": (*eye_r, 0.08),
        **_arm_joints("left", 1.0, half_shoulders, sh_y, upper, lower),
        **_arm_joints("right", -1.0, half_shoulders, sh_y, upper, lower),
        **_leg_joints("left", half_hips, hip_y, thigh, shin),
        **_leg_joints("right", -half_hips, hip_y, thigh, shin),
    }
