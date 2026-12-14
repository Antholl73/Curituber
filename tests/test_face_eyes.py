"""Ojos del personaje: detección, lo marcado a mano, colores de párpado y guardado en el .glb."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from curituber.avatar.character import build_rigged_character_mesh
from curituber.avatar.face_features import detect_face_features
from curituber.avatar.glb_writer import write_rigged_glb
from curituber.avatar.landmarks import infer_character_layout
from curituber.render.glb_loader import load_glb_avatar
from test_face_features import _draw_character

_W, _H = 320, 420


def _detect(**kwargs):
    rgb, alpha, pose = _draw_character()
    layout = infer_character_layout(alpha, pose)
    return detect_face_features(rgb, alpha, layout, pose_keypoints=pose, **kwargs), layout


def test_eyes_are_found_where_they_are_drawn_and_boxed_to_their_opening() -> None:
    feats, _ = _detect()
    left, right = feats.eyes.left, feats.eyes.right
    assert left.present and right.present
    # El ojo izquierdo del personaje cae a la derecha de la imagen (dibujado en x = 176 y 144).
    assert abs(left.center_uv[0] - 176 / _W) < 0.02 and abs(right.center_uv[0] - 144 / _W) < 0.02
    assert abs(left.center_uv[1] - 76 / _H) < 0.02
    assert feats.has_eyes
    # El recuadro es la abertura del ojo (dibujado de 16 x 12 px): ni la mitad ni el doble.
    rx, ry = left.radius_uv
    assert 0.5 * 8 / _W < rx < 2.0 * 8 / _W and 0.5 * 6 / _H < ry < 2.0 * 6 / _H


def test_a_dark_visor_over_the_eyes_means_there_is_nothing_to_blink() -> None:
    rgb, alpha, pose = _draw_character()
    img = Image.fromarray(rgb)
    ImageDraw.Draw(img).rectangle([124, 64, 196, 88], fill=(18, 18, 24))
    layout = infer_character_layout(alpha, pose)
    feats = detect_face_features(np.asarray(img), alpha, layout, pose_keypoints=pose)
    assert not feats.eyes.left.present and not feats.eyes.right.present
    assert feats.has_eyes is False


def test_a_plain_face_without_eyes_is_not_given_eyelids() -> None:
    rgb, alpha, pose = _draw_character()
    img = Image.fromarray(rgb)
    ImageDraw.Draw(img).rectangle([126, 62, 194, 90], fill=(238, 205, 185))  # Borra los ojos
    layout = infer_character_layout(alpha, pose)
    feats = detect_face_features(np.asarray(img), alpha, layout, pose_keypoints=pose)
    assert feats.has_eyes is False


def test_manual_eyes_override_detection_position_size_and_absence() -> None:
    feats, layout = _detect(
        manual_face={"eye_l": (0.60, 0.20), "eye_r": None, "mouth": (0.5, 0.25)},
        manual_sizes={"eye_l": (0.03, 0.012), "mouth": (0.05, 0.02)},
    )
    assert feats.eyes.left.present and feats.eyes.left.source == "manual"
    assert feats.eyes.left.center_uv == (0.60, 0.20)
    assert feats.eyes.left.radius_uv == (0.03, 0.012)
    assert not feats.eyes.right.present  # Marcado como ausente a mano
    assert feats.mouth.radius_uv == (0.05, 0.02)
    # La caja 3D que viaja al .glb sale del tamaño marcado.
    box = feats.to_metadata(layout)["eyes"]["left"]["box_m"]  # type: ignore[index]
    assert abs(box[2] / box[3] - (0.03 * layout.aspect_w_over_h) / 0.012) < 0.01


def test_eye_boxes_and_colours_survive_the_glb_and_old_files_have_no_eyes(tmp_path: Path) -> None:
    rgb, alpha, pose = _draw_character()
    layout = infer_character_layout(alpha, pose)
    feats = detect_face_features(rgb, alpha, layout, pose_keypoints=pose)
    mesh = build_rigged_character_mesh(alpha, alpha * 0.5, layout, grid_height=80)
    atlas = np.full((16, 16, 4), 255, dtype=np.uint8)
    write_rigged_glb(
        mesh, atlas, tmp_path / "a.glb", info={"face_features": feats.to_metadata(layout)}
    )
    rig = load_glb_avatar(tmp_path / "a.glb").face_rig
    assert rig.has_eyes and rig.eye_left_box is not None and rig.eye_right_box is not None
    assert rig.eye_left_box[0] > 0 > rig.eye_right_box[0]  # izq = lado +x

    # Un .glb de antes de los ojos (solo trae la boca) no los anima, pero conserva su boca.
    legacy = {"mouth": {"present": True, "box_m": [0.0, 1.5, 0.02, 0.01]}, "chin_y_m": 1.4}
    write_rigged_glb(mesh, atlas, tmp_path / "old.glb", info={"face_features": legacy})
    old = load_glb_avatar(tmp_path / "old.glb").face_rig
    assert old.has_eyes is False and old.has_shader_face is True
