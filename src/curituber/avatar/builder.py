"""Conversión de una imagen en avatar .glb (pesada: corre en el subproceso de importación)."""

from __future__ import annotations

from pathlib import Path

from curituber.assets.models import MODEL_SPECS, ensure_models, get_models_dir
from curituber.avatar.advice import review_import, review_views
from curituber.avatar.body_grid import sample_body
from curituber.avatar.character import VIEWS_DETAIL, build_from_image, build_from_views
from curituber.avatar.glb_writer import write_rigged_glb
from curituber.avatar.landmarks import infer_character_layout
from curituber.avatar.mesh_builder import RiggedCharacterMesh
from curituber.avatar.pose_points import (
    CHIN_LANDMARK,
    MIN_CONFIDENCE,
    ManualPoints,
    finger_tips_in_crop,
)
from curituber.avatar.side_profile import refine_chin_from_profiles
from curituber.avatar.vision import detect_points, extract_reference_vision
from curituber.retarget.skeleton import CANONICAL_BONES, FINGER_NAMES


def _rigged_finger_counts(mesh: RiggedCharacterMesh) -> list[int]:
    index = {name: i for i, name in enumerate(CANONICAL_BONES)}
    counts: list[int] = []
    for side in ("left", "right"):
        n = 0
        for fname in FINGER_NAMES:
            ji = index[f"{side}{fname}"]
            if ((mesh.weights * (mesh.joints == ji)).sum(axis=1) > 0.2).any():
                n += 1
        counts.append(n)
    return counts


def _model_paths(keys: list[str], models_dir: Path | None, auto_download: bool) -> dict[str, Path]:
    folder = get_models_dir(models_dir)
    if auto_download:
        return ensure_models(keys, models_dir=folder)
    return {k: folder / MODEL_SPECS[k].filename for k in keys}


def find_points(image: Path, *, models_dir: Path | None = None) -> ManualPoints:
    """Puntos del cuerpo detectados, como punto de partida para corregirlos a mano."""
    paths = _model_paths(["isnet", "pose_art"], models_dir, auto_download=True)
    return detect_points(image, isnet_path=paths["isnet"], pose_path=paths["pose_art"])


def convert_image(
    image: Path,
    output: Path,
    *,
    manual_points: ManualPoints | None,
    models_dir: Path | None,
    auto_download: bool,
    force_matting: bool,
    prefer_gpu: bool,
    grid_height: int,
    max_tex_dim: int,
) -> None:
    """Imagen -> recorte y pose -> partes -> malla riggeada -> .glb con su informe."""
    paths = _model_paths(["isnet", "depth_small", "pose_art"], models_dir, auto_download)
    seen = extract_reference_vision(
        image,
        isnet_path=paths["isnet"],
        depth_path=paths["depth_small"],
        pose_path=paths["pose_art"],
        manual_points=manual_points,
        force_matting=force_matting,
        prefer_gpu=prefer_gpu,
        max_dim=max_tex_dim,
    )
    layout = infer_character_layout(seen.alpha, seen.pose_keypoints, depth=seen.depth)
    has_manual_chin = (
        seen.pose_keypoints is not None
        and float(seen.pose_keypoints[CHIN_LANDMARK, 2]) >= MIN_CONFIDENCE
    )
    if seen.views.sides and not has_manual_chin:
        layout = refine_chin_from_profiles(layout, seen.alpha, seen.views.sides)
    several = seen.views.count > 1
    detail = VIEWS_DETAIL if several else 1.0
    body = sample_body(seen.alpha, layout, grid_height=round(grid_height * detail))
    manual_fingers = finger_tips_in_crop(manual_points, seen.views.front.crop_box)
    if several:
        mesh, atlas = build_from_views(
            seen.views, seen.depth, layout, body, manual_fingers=manual_fingers
        )
    else:
        mesh, atlas = build_from_image(
            seen.rgba, seen.alpha, seen.depth, layout, body, manual_fingers=manual_fingers
        )
    notes = review_views(seen.views) + list(review_import(seen.alpha, layout, body.parts))
    write_rigged_glb(
        mesh,
        atlas,
        output,
        info={
            "views": seen.views.count,
            "vertices": len(mesh.positions),
            "triangles": len(mesh.indices) // 3,
            "full_body": layout.is_full_body,
            "pose": bool(layout.limbs),
            "fingers": _rigged_finger_counts(mesh),
            "notes": notes,
            "source_image": str(image.resolve()),
        },
    )
