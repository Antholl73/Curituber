"""Construcción de la malla 3D del avatar, por partes y con skinning en pose T."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np

from curituber.avatar.body_grid import BodyGrid
from curituber.avatar.finger_capsules import build_finger_capsules
from curituber.avatar.hand_rig import FingerSpec, detect_hand_fingers
from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.palm_shape import hand_coords, thin_palm, thumb_web_weights, trim_palm
from curituber.avatar.parts import ARMS, HEAD, L_ARM, L_LEG, LEGS, R_ARM, R_LEG, TORSO
from curituber.avatar.pose_points import ManualHandGuides
from curituber.avatar.rest_skeleton import Joint, fit_rest_skeleton
from curituber.avatar.sculpt import Painter, Shaper, Sheet
from curituber.avatar.skinning import (
    PosedPart,
    hand_pronation_angle,
    pose_limb,
    pose_trunk,
    pronate_arm,
)
from curituber.avatar.surface import grid_triangles, smooth_normals

_JOINT_COVER_M = (0.02, 0.09)  # Radio mínimo y máximo del solape en hombros y cadera
_JOINT_SUNK = 0.2  # Cuánto se hunde ese solape respecto al grosor de la extremidad
_JOINT_SUNK_CELLS = 4.0
_KERNEL = np.ones((3, 3), dtype=np.uint8)


@dataclass
class RiggedCharacterMesh:
    """Malla 3D y esqueleto proporcional listos para exportar a .glb."""

    positions: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    uvs: np.ndarray  # (V, 2) float32
    joints: np.ndarray  # (V, 4) uint16
    weights: np.ndarray  # (V, 4) float32
    indices: np.ndarray  # (I,) uint32
    joint_positions: dict[str, Joint]


def _dilate(mask: np.ndarray) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _KERNEL) > 0


class _MeshBuilder:
    """Acumula láminas (frente/espalda) de cada parte en una única malla."""

    def __init__(
        self,
        body: BodyGrid,
        layout: CharacterLayout,
        shaper: Shaper,
        painter: Painter,
        *,
        front_alpha: np.ndarray | None = None,
        manual_fingers: ManualHandGuides | None = None,
    ) -> None:
        self._body = body
        self._layout = layout
        self._shaper = shaper
        self._painter = painter
        self._front_alpha = front_alpha
        self._manual_fingers = manual_fingers or {}
        self._rest = fit_rest_skeleton(layout)
        self._chunks: list[tuple[np.ndarray, ...]] = []
        self._vertices = 0

    def _joint_cover(self, part: int) -> np.ndarray:
        """Disco sobre hombro o cadera: evita huecos al girar la extremidad."""
        point = {
            L_ARM: self._layout.sh_l,
            R_ARM: self._layout.sh_r,
            L_LEG: self._layout.hip_l,
            R_LEG: self._layout.hip_r,
        }[part]
        cx, cy = self._layout.to_world_xy(*point)
        distance = np.hypot(self._body.x - cx, self._body.y - cy)
        own = self._body.parts.labels == part
        inside = cv2.distanceTransform(own.astype(np.uint8), cv2.DIST_L2, 5) * self._body.cell_m
        near = distance < 2.0 * _JOINT_COVER_M[1]
        radius = float(inside[near & own].max()) if np.any(near & own) else 0.0
        return self._body.fg & (distance <= np.clip(radius, *_JOINT_COVER_M))

    def _limb_progress(self, part: int, mask: np.ndarray) -> np.ndarray:
        own = self._body.parts.labels == part
        # Fuera de su propia zona (disco de unión) la extremidad sigue a su primer hueso.
        raw = np.where(own, self._body.parts.progress, 0.0).astype(np.float32)
        known = cv2.blur(own.astype(np.float32), (5, 5))
        smooth = cv2.blur(raw, (5, 5)) / np.maximum(known, 1e-6)
        return np.where(known > 0.0, smooth, 0.0)[mask]

    def _pose(
        self, part: int, mask: np.ndarray, *, has_finger_capsules: bool = False
    ) -> tuple[PosedPart, np.ndarray | None]:
        xy = np.stack([self._body.x[mask], self._body.y[mask]], axis=1).astype(np.float64)
        if part in (HEAD, TORSO):
            return pose_trunk(part, xy, self._layout, self._rest), None
        progress = self._limb_progress(part, mask)
        reach = self._body.parts.reach[mask] * self._body.cell_m
        return (
            pose_limb(
                part,
                xy,
                progress,
                reach,
                self._layout,
                self._rest,
                has_finger_capsules=has_finger_capsules,
            ),
            progress,
        )

    def _add_sheet(
        self,
        part: int,
        mask: np.ndarray,
        z: np.ndarray,
        seam: np.ndarray | None = None,
        *,
        is_back: bool = False,
        is_covered: bool = False,
        pronation: float = 0.0,
        fingers: list[FingerSpec] | None = None,
        shift: np.ndarray | None = None,
    ) -> None:
        """`seam` marca las celdas donde las dos caras se juntan aunque no sea en z=0.

        `shift` (gh, gw, 2) mueve en x, y cada celda ya enderezada: el corte de la palma.
        """
        triangles = grid_triangles(mask)
        if not len(triangles):
            return
        if is_back:
            triangles = triangles[:, [0, 2, 1]]
        posed, progress = self._pose(part, mask, has_finger_capsules=fingers is not None)
        joints, weights = posed.joints, posed.weights
        if fingers is not None:
            joints, weights = thumb_web_weights(
                posed.xy, joints, weights, part, self._rest, fingers
            )
        positions = np.column_stack([posed.xy, z[mask]]).astype(np.float32)
        if shift is not None:
            positions[:, :2] += shift[mask]
        normals = smooth_normals(positions, triangles)
        # En el canto las dos caras comparten normal, o la luz marcaría la costura.
        sideways = np.hypot(normals[:, 0], normals[:, 1])
        on_rim = positions[:, 2] == 0.0
        if seam is not None:
            on_rim |= seam[mask]  # La cabeza adelantada tiene el canto delante de z=0
        rim = on_rim & (sideways > 1e-3)
        normals[rim, :2] /= sideways[rim, None]
        normals[rim, 2] = 0.0
        if abs(pronation) > 1e-4 and progress is not None:
            arm_y = self._rest["leftUpperArm" if part == L_ARM else "rightUpperArm"][1]
            positions, normals = pronate_arm(positions, normals, progress, arm_y, pronation)
        sheet = Sheet(part, mask, z, normals, is_back, is_covered, rim)
        self._chunks.append(
            (
                positions,
                normals,
                self._painter.paint(sheet).astype(np.float32),
                joints,
                weights,
                (triangles.ravel() + self._vertices).astype(np.uint32),
            )
        )
        self._vertices += len(positions)

    def _add_finger_capsules(self, part: int, fingers: list[FingerSpec], pronation: float) -> None:
        f_mesh = build_finger_capsules(part, self._layout, self._rest, fingers, pronation)
        self._rest.update(f_mesh.knuckles)
        uvs = self._painter.paint_fingers(part, f_mesh).astype(np.float32)
        self._chunks.append(
            (
                f_mesh.positions,
                f_mesh.normals,
                uvs,
                f_mesh.joints,
                f_mesh.weights,
                (f_mesh.indices + self._vertices).astype(np.uint32),
            )
        )
        self._vertices += len(f_mesh.positions)

    def add_part(self, part: int) -> None:
        labels = self._body.parts.labels
        own = np.isin(labels, (HEAD, TORSO)) if part == TORSO else (labels == part)
        if int(own.sum()) < 6:
            return
        mask = _dilate(own | self._joint_cover(part)) if part in ARMS + LEGS else _dilate(own)
        mask &= self._body.fg

        pronation = 0.0
        fingers: list[FingerSpec] | None = None
        along = np.full(mask.shape, np.nan, dtype=np.float64)  # Metros desde la muñeca
        shift: np.ndarray | None = None
        if part in ARMS:
            posed_own, prog_own = self._pose(part, own)
            assert prog_own is not None
            reach_own = self._body.parts.reach[own] * self._body.cell_m
            pronation = hand_pronation_angle(part, posed_own.xy, prog_own, reach_own, self._rest)
            side = "left" if part == L_ARM else "right"
            side_guides = self._manual_fingers.get(side)
            if abs(pronation) > 1e-4 or side_guides:
                hi_alpha = (
                    self._front_alpha
                    if self._front_alpha is not None
                    else self._body.fg.astype(np.float32)
                )
                fingers = detect_hand_fingers(
                    hi_alpha, self._layout, part, manual_guides=side_guides
                )
                if fingers is not None:
                    if abs(pronation) < 1e-4:
                        pronation = float(np.pi * 0.5)
                    posed_m, prog_m = self._pose(part, mask, has_finger_capsules=True)
                    assert prog_m is not None
                    cell_m = self._body.cell_m
                    reach_m = self._body.parts.reach[mask] * cell_m
                    along[mask] = hand_coords(posed_m.xy, part, self._rest)[0]
                    mask, shift = trim_palm(
                        mask, posed_m.xy, prog_m, reach_m, part, self._rest, fingers, cell_m
                    )

        if part in ARMS:
            context = mask
        else:
            body = np.isin(labels, (HEAD, TORSO) + (LEGS if part == TORSO else (part,)))
            context = (_dilate(body) & self._body.fg) | mask
        hidden = self._body.parts.behind_arms if part == TORSO else np.zeros_like(own)
        if hidden.any():
            hidden = _dilate(hidden) & self._body.fg
            context = context | hidden
        whole = mask | hidden
        front, back = self._shaper.heights(part, whole, context)
        if part in ARMS + LEGS:
            # La unión queda metida bajo el tronco: solo asoma al girar la extremidad.
            away = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 5)
            sunk = 1.0 - _JOINT_SUNK * np.clip(away / _JOINT_SUNK_CELLS, 0.0, 1.0)
            front, back = front * sunk, back * sunk
        if fingers is not None:
            front, back = thin_palm(front, back, mask, along, fingers)
        seam = front == back
        add_limb = partial(self._add_sheet, pronation=pronation, fingers=fingers, shift=shift)
        add_limb(part, mask, front, seam)
        if hidden.any():
            self._add_sheet(part, hidden, front - 0.004, is_covered=True)
        add_limb(part, whole, back, seam, is_back=True)
        if fingers is not None:
            self._add_finger_capsules(part, fingers, pronation)

    def finish(self) -> RiggedCharacterMesh:
        if not self._chunks:
            raise ValueError("No se pudieron generar triángulos 3D válidos para el avatar.")
        fields = [np.concatenate(column, axis=0) for column in zip(*self._chunks)]
        fields[2] = fields[2] / np.array(self._painter.size, dtype=np.float32)
        return RiggedCharacterMesh(*fields, joint_positions=self._rest)


def assemble_character(
    body: BodyGrid,
    layout: CharacterLayout,
    shaper: Shaper,
    painter: Painter,
    *,
    front_alpha: np.ndarray | None = None,
    manual_fingers: ManualHandGuides | None = None,
) -> RiggedCharacterMesh:
    """Monta la malla riggeada en pose T; al terminar, `painter.atlas` es su textura."""
    builder = _MeshBuilder(
        body, layout, shaper, painter, front_alpha=front_alpha, manual_fingers=manual_fingers
    )
    for part in (TORSO, *ARMS, *LEGS):
        builder.add_part(part)
    return builder.finish()
