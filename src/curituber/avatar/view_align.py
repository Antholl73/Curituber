"""Lleva cada punto de la vista frontal a su sitio en la vista de espaldas.

Una IA nunca dibuja dos veces la misma pose exacta: se alinea hueso a hueso.
"""

from __future__ import annotations

import numpy as np

from curituber.avatar.body_grid import BodyGrid
from curituber.avatar.character_views import CharacterView
from curituber.avatar.landmarks import (
    LEFT_ARM_LIMB,
    LEFT_LEG_LIMB,
    RIGHT_ARM_LIMB,
    RIGHT_LEG_LIMB,
    CharacterLayout,
    infer_character_layout,
)
from curituber.avatar.parts import HEAD, L_ARM, L_LEG, R_ARM, R_LEG, TORSO
from curituber.avatar.rest_skeleton import Joint
from curituber.avatar.side_profile import vertical_span
from curituber.avatar.skinning import pose_limb

_LIMB_JOINTS = {
    "leftUpperArm": "sh_l",
    "leftLowerArm": "el_l",
    "leftHand": "wr_l",
    "rightUpperArm": "sh_r",
    "rightLowerArm": "el_r",
    "rightHand": "wr_r",
    "leftUpperLeg": "hip_l",
    "leftLowerLeg": "kn_l",
    "leftFoot": "an_l",
    "rightUpperLeg": "hip_r",
    "rightLowerLeg": "kn_r",
    "rightFoot": "an_r",
}


_PART_LIMB = {
    L_ARM: LEFT_ARM_LIMB,
    R_ARM: RIGHT_ARM_LIMB,
    L_LEG: LEFT_LEG_LIMB,
    R_LEG: RIGHT_LEG_LIMB,
}


def _middle(layout: CharacterLayout, a: str, b: str) -> tuple[float, float]:
    left, right = getattr(layout, a), getattr(layout, b)
    return layout.to_world_xy(0.5 * (left[0] + right[0]), 0.5 * (left[1] + right[1]))


class BackAlignment:
    """Correspondencia entre la vista frontal y la de espaldas (ya reflejada)."""

    def __init__(
        self, body: BodyGrid, front: CharacterView, layout: CharacterLayout, back: CharacterView
    ) -> None:
        self._body = body
        self._front = layout
        self._back = infer_character_layout(back.alpha, back.pose_keypoints)
        self._joints: dict[str, Joint] = {
            bone: (*self._back.to_world_xy(*getattr(self._back, name)), 0.0)
            for bone, name in _LIMB_JOINTS.items()
        }
        self._front_axis = self._trunk_axis(layout, front.alpha)
        self._back_axis = self._trunk_axis(self._back, back.alpha)
        # Si el frente es cuerpo completo pero falda/capa/silueta ocultó las piernas atrás,
        # usar la proporción vertical real de cadera del frente en lugar de 0.95*alto.
        if layout.is_full_body and not self._back.is_full_body:
            f_sh, f_hip, f_bot = (
                self._front_axis[2, 1],
                self._front_axis[1, 1],
                self._front_axis[0, 1],
            )
            b_sh, b_bot = self._back_axis[2, 1], self._back_axis[0, 1]
            t_hip = float(np.clip((f_hip - f_bot) / max(1e-3, f_sh - f_bot), 0.15, 0.85))
            self._back_axis[1, 1] = b_bot + t_hip * (b_sh - b_bot)

    @staticmethod
    def _trunk_axis(layout: CharacterLayout, alpha: np.ndarray) -> np.ndarray:
        """Filas (x, y) en metros, de abajo arriba: base, cadera, hombros y coronilla."""
        top, bottom = vertical_span(alpha)
        hips, neck = _middle(layout, "hip_l", "hip_r"), _middle(layout, "sh_l", "sh_r")
        floor_y, top_y = layout.to_world_xy(0.0, bottom)[1], layout.to_world_xy(0.0, top)[1]
        return np.array([(hips[0], floor_y), hips, neck, (neck[0], top_y)])

    def locate(self, part: int, mask: np.ndarray) -> np.ndarray:
        """Coordenadas (u, v) en la vista de espaldas de las celdas de una parte."""
        body = self._body
        xy = np.stack([body.x[mask], body.y[mask]], axis=1).astype(np.float64)
        if part in (HEAD, TORSO) or _PART_LIMB.get(part) not in self._back.limbs:
            ours, theirs = self._front_axis, self._back_axis
            scale_x = (theirs[-1, 1] - theirs[0, 1]) / max(1e-3, ours[-1, 1] - ours[0, 1])
            x = np.interp(xy[:, 1], ours[:, 1], theirs[:, 0])
            x += (xy[:, 0] - np.interp(xy[:, 1], ours[:, 1], ours[:, 0])) * scale_x
            moved = np.stack([x, np.interp(xy[:, 1], ours[:, 1], theirs[:, 1])], axis=1)
        else:
            own = body.parts.labels == part
            progress = np.where(own, body.parts.progress, 0.0)[mask]
            reach = body.parts.reach[mask] * body.cell_m
            moved = pose_limb(part, xy, progress, reach, self._front, self._joints).xy
        return np.stack(self._back.to_image_uv(moved[:, 0], moved[:, 1]), axis=1)

    def locate_uv(self, part: int, front_uv: np.ndarray) -> np.ndarray:
        """Lleva coordenadas `(u, v)` arbitrarias de la mano frontal a la vista de espaldas."""
        u = front_uv[:, 0].astype(np.float64)
        v = front_uv[:, 1].astype(np.float64)
        wx = (u - self._front.center_x) * self._front.aspect_w_over_h * self._front.meter_per_norm_y
        wy = self._front.world_offset_y + (self._front.bottom_y - v) * self._front.meter_per_norm_y
        xy = np.stack([wx, wy], axis=1)
        if part in (HEAD, TORSO) or _PART_LIMB.get(part) not in self._back.limbs:
            ours, theirs = self._front_axis, self._back_axis
            scale_x = (theirs[-1, 1] - theirs[0, 1]) / max(1e-3, ours[-1, 1] - ours[0, 1])
            x = np.interp(xy[:, 1], ours[:, 1], theirs[:, 0])
            x += (xy[:, 0] - np.interp(xy[:, 1], ours[:, 1], ours[:, 0])) * scale_x
            moved = np.stack([x, np.interp(xy[:, 1], ours[:, 1], theirs[:, 1])], axis=1)
        else:
            progress = np.full(len(xy), 2.5, dtype=np.float32)
            reach = np.zeros(len(xy), dtype=np.float32)
            moved = pose_limb(part, xy, progress, reach, self._front, self._joints).xy
        return np.stack(self._back.to_image_uv(moved[:, 0], moved[:, 1]), axis=1)
