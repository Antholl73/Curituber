"""Convierte lo visto en las imágenes en un personaje 3D: malla riggeada y textura."""

from __future__ import annotations

import numpy as np

from curituber.avatar.back_texture import build_dual_texture_atlas, synthesize_back_rgba
from curituber.avatar.body_grid import BodyGrid, sample_body
from curituber.avatar.character_views import CharacterViews
from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.mesh_builder import RiggedCharacterMesh, assemble_character
from curituber.avatar.pose_points import ManualHandGuides
from curituber.avatar.sculpt import DualPainter, TypicalShaper
from curituber.avatar.side_profile import SideProfile
from curituber.avatar.view_align import BackAlignment
from curituber.avatar.views_painter import ViewsPainter
from curituber.avatar.views_shaper import ViewsShaper

VIEWS_DETAIL = 1.4  # Con varias vistas hay detalle de sobra para una malla más fina


def build_from_image(
    rgba: np.ndarray,
    alpha: np.ndarray,
    depth: np.ndarray,
    layout: CharacterLayout,
    body: BodyGrid,
    *,
    manual_fingers: ManualHandGuides | None = None,
) -> tuple[RiggedCharacterMesh, np.ndarray]:
    """Personaje a partir de una sola imagen: grosor típico y espalda inventada."""
    atlas = build_dual_texture_atlas(rgba, alpha, layout, parts=body.parts)
    painter = DualPainter(body, atlas)
    mesh = assemble_character(
        body,
        layout,
        TypicalShaper(body, depth),
        painter,
        front_alpha=alpha,
        manual_fingers=manual_fingers,
    )
    return mesh, atlas


def build_from_views(
    views: CharacterViews,
    depth: np.ndarray,
    layout: CharacterLayout,
    body: BodyGrid,
    *,
    manual_fingers: ManualHandGuides | None = None,
) -> tuple[RiggedCharacterMesh, np.ndarray]:
    """Personaje a partir de varias vistas: grosor, espalda y costados reales."""
    front, back = views.front, views.back
    sides = {
        name: (view.rgba, SideProfile(view, layout, front.alpha))
        for name, view in (("left", views.left), ("right", views.right))
        if view is not None
    }
    painter = ViewsPainter(
        body,
        front.rgba,
        back.rgba if back is not None else synthesize_back_rgba(front.rgba, front.alpha, layout),
        BackAlignment(body, front, layout, back) if back is not None else None,
        sides,
    )
    shaper = ViewsShaper(body, [profile for _, profile in sides.values()], depth, layout)
    mesh = assemble_character(
        body,
        layout,
        shaper,
        painter,
        front_alpha=front.alpha,
        manual_fingers=manual_fingers,
    )
    return mesh, painter.atlas


def build_rigged_character_mesh(
    alpha: np.ndarray, depth: np.ndarray, layout: CharacterLayout, *, grid_height: int = 160
) -> RiggedCharacterMesh:
    """Solo la malla de una imagen, con la textura en el atlas doble habitual."""
    body = sample_body(alpha, layout, grid_height=grid_height)
    blank = np.zeros((1, 1, 4), dtype=np.uint8)
    return assemble_character(body, layout, TypicalShaper(body, depth), DualPainter(body, blank))
