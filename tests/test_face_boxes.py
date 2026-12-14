"""Recuadros de ojos y boca del editor: guías, asas para cambiar el tamaño y guardado."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from curituber.app.points_editor import _render_view
from curituber.app.points_face import (
    HANDLES,
    MAX_HALF,
    MIN_HALF,
    guess_boxes,
    handle_name,
    handle_point,
    resize_to,
    split_handle,
)
from curituber.app.points_model import PointsModel
from curituber.avatar.pose_points import face_sizes_in_crop, load_points, save_points

_BODY = {
    "nariz": (0.50, 0.20),
    "menton": (0.50, 0.30),
    "hombro izq": (0.62, 0.36),
    "hombro der": (0.38, 0.36),
}
_FACE = {
    "ojo izq": (0.54, 0.16),
    "ojo izq tam": (0.020, 0.008),
    "ojo der": (0.46, 0.16),
    "ojo der tam": (0.020, 0.008),
    "boca": (0.50, 0.245),
    "boca tam": (0.030, 0.010),
}


def _face_model(**extra: tuple[float, float] | None) -> PointsModel:
    model = PointsModel({**_BODY, **_FACE, **extra}, image_aspect=0.75)
    while model.mode != "face":
        model.cycle_mode()
    return model


def _drag(model: PointsModel, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Pulsa el ratón sobre `start`, lo arrastra hasta `end` y lo suelta."""
    for pos, left in ((start, True), (end, True), (end, False)):
        model.update(*pos, left=left, right=False, pick_radius=0.006)


def test_geometry_of_handles_is_symmetric_around_the_centre() -> None:
    centre, size = (0.4, 0.3), (0.03, 0.01)
    assert np.allclose(handle_point(centre, size, "e"), (0.43, 0.3))
    assert np.allclose(handle_point(centre, size, "nw"), (0.37, 0.29))
    assert np.allclose(handle_point(centre, size, "s"), (0.4, 0.31))
    assert split_handle(handle_name("boca", "ne")) == ("boca", "ne")
    assert split_handle("boca") is None and split_handle("nariz:e") is None

    # Un asa de lado solo cambia el ancho; una de arriba, el alto; una esquina, los dos.
    assert np.allclose(resize_to(centre, size, "e", 0.45, 0.5), (0.05, 0.01))
    assert np.allclose(resize_to(centre, size, "n", 0.9, 0.28), (0.03, 0.02))
    assert np.allclose(resize_to(centre, size, "sw", 0.35, 0.34), (0.05, 0.04))
    # Pasar al otro lado del centro no da tamaños negativos, y hay un mínimo y un máximo.
    assert np.isclose(resize_to(centre, size, "w", 0.5, 0.3)[0], 0.1)
    assert resize_to(centre, size, "e", 0.4, 0.3)[0] == MIN_HALF
    assert resize_to(centre, size, "e", 2.0, 0.3)[0] == MAX_HALF
    assert len(HANDLES) == 8


def test_default_boxes_follow_the_character_side_convention() -> None:
    nose, chin = (0.5, 0.2), (0.5, 0.3)
    boxes = guess_boxes(nose, chin, image_aspect=0.75)
    (lx, ly), (llx, lly) = boxes["ojo izq"][0], boxes["ojo der"][0]
    assert lx > nose[0] > llx and ly == lly < nose[1]  # "izq" cae a la derecha de la imagen
    assert nose[1] < boxes["boca"][0][1] < chin[1]
    for center, (rx, ry) in boxes.values():
        assert rx > ry > 0 and 0 < center[0] < 1 and 0 < center[1] < 1
    # En una imagen más ancha que alta, el mismo tramo vertical ocupa menos ancho.
    wide = guess_boxes(nose, chin, image_aspect=2.0)
    assert wide["boca"][1][0] < boxes["boca"][1][0]


def test_dragging_a_handle_resizes_the_box_and_keeps_its_centre() -> None:
    model = _face_model()
    assert len(model.active_handles()) == 24  # 3 recuadros presentes x 8 asas
    centre = model.position["boca"]

    east = model.locate("boca:e")
    _drag(model, east, (east[0] + 0.02, east[1] + 0.003))
    assert model.position["boca"] == centre
    assert np.isclose(model.size["boca"][0], 0.05, atol=1e-6)  # El lado no cambia el alto
    assert model.size["boca"][1] == 0.010

    corner = model.locate("boca:se")
    _drag(model, corner, (centre[0] + 0.04, centre[1] + 0.02))
    assert np.allclose(model.size["boca"], (0.04, 0.02))

    saved = model.result()
    assert saved["boca"] == centre and np.allclose(saved["boca tam"], (0.04, 0.02))
    assert saved["ojo izq tam"] == (0.020, 0.008)  # Los demás recuadros no cambian


def test_centre_wins_over_handles_and_right_click_never_hides_a_handle() -> None:
    model = _face_model()
    # Con el ratón justo en el centro del ojo, aunque el recuadro sea chico, se mueve el ojo.
    assert model.nearest(*model.position["ojo izq"], pick_radius=0.05) == "ojo izq"
    handle_at = model.locate("ojo izq:n")
    model.update(*handle_at, left=False, right=True, pick_radius=0.004)
    model.update(*handle_at, left=False, right=False, pick_radius=0.004)
    assert "ojo izq" not in model.hidden

    # Clic derecho en el centro lo marca ausente: sin asas y guardado como None.
    model.update(*model.position["ojo izq"], left=False, right=True, pick_radius=0.004)
    assert "ojo izq" in model.hidden
    assert not any(h.startswith("ojo izq:") for h in model.active_handles())
    saved = model.result()
    assert saved["ojo izq"] is None and "ojo izq tam" not in saved


def test_sizes_survive_saving_and_loading_and_convert_to_the_front_crop(tmp_path: Path) -> None:
    model = _face_model()
    path = tmp_path / "points.json"
    save_points(path, model.result())
    loaded = load_points(path)
    assert loaded is not None and loaded["boca tam"] == (0.030, 0.010)

    # Medio tamaño de la imagen -> fracción del recorte frontal (ancho 0.5, alto 0.8).
    sizes = face_sizes_in_crop({"boca tam": (0.05, 0.04)}, (0.25, 0.1, 0.5, 0.8))
    assert list(sizes) == ["mouth"] and np.allclose(sizes["mouth"], (0.1, 0.05))
    assert face_sizes_in_crop({"boca": (0.5, 0.5)}, (0.0, 0.0, 1.0, 1.0)) == {}
    assert face_sizes_in_crop(None, (0.0, 0.0, 1.0, 1.0)) == {}


def test_regrouping_the_face_resets_boxes_to_their_guides() -> None:
    model = _face_model()
    model.size["boca"] = (0.2, 0.1)
    model.position["ojo izq"] = (0.9, 0.9)
    model.regroup_active_points()
    guess = guess_boxes(model.position["nariz"], model.position["menton"], 0.75)
    assert np.allclose(model.size["boca"], guess["boca"][1])
    assert np.allclose(model.position["ojo izq"], guess["ojo izq"][0], atol=1e-6)


def test_face_mode_draws_each_box_and_its_handles() -> None:
    image = np.full((400, 300, 3), 200, dtype=np.uint8)
    model = _face_model()
    shown, _ = _render_view(image, model, model.viewport(), (600, 800))
    model.hidden.update({"ojo izq", "ojo der", "boca"})
    hidden, _ = _render_view(image, model, model.viewport(), (600, 800))
    changed = np.abs(shown.astype(int) - hidden.astype(int)).max(axis=2) > 12
    assert shown.shape == (800, 600, 3) and int(changed.sum()) > 300
    # Cada recuadro deja su zona marcada: los tres puntos de reposo tienen cambios cerca.
    for name in ("ojo izq", "ojo der", "boca"):
        cx, cy = model.position[name]
        vx, vy, vw, vh = model.viewport()
        px, py = int((cx - vx) / vw * 600), int((cy - vy) / vh * 800)
        assert changed[max(0, py - 40) : py + 40, max(0, px - 60) : px + 60].any()
