"""Hojas con varias vistas del personaje: separarlas, darles volumen y pintarlas.

El personaje de prueba lleva un color distinto por vista, así que basta mirar de qué color
queda cada lado del avatar para saber si usó la vista correcta.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from curituber.avatar import vision
from curituber.avatar.advice import review_views
from curituber.avatar.body_grid import sample_body
from curituber.avatar.character import build_from_views
from curituber.avatar.character_views import CharacterView, CharacterViews, align_views, view_kind
from curituber.avatar.charts import unfold
from curituber.avatar.landmarks import CharacterLayout, infer_character_layout
from curituber.avatar.mesh_builder import RiggedCharacterMesh
from curituber.avatar.side_profile import SideProfile
from curituber.avatar.view_colors import light_gain
from curituber.avatar.view_sheet import find_figures
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

H, FRONT_W, SIDE_W = 400, 300, 200
BLUE, GREEN, RED, YELLOW = (40, 60, 230), (40, 200, 60), (220, 40, 40), (230, 210, 40)
Pixel = tuple[int, int]

ARM_L, ARM_R = (
    (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
)
LEG_L, LEG_R = (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)

FRONT: dict[int, Pixel] = {
    NOSE: (150, 60),
    LEFT_EAR: (170, 60),
    RIGHT_EAR: (130, 60),
    **dict(zip(ARM_L, [(185, 115), (218, 165), (245, 215)])),
    **dict(zip(ARM_R, [(115, 115), (82, 165), (55, 215)])),
    **dict(zip(LEG_L, [(170, 220), (174, 295), (176, 365)])),
    **dict(zip(LEG_R, [(130, 220), (126, 295), (124, 365)])),
}
# Perfil que mira a la derecha: los dos costados coinciden y el brazo cuelga.
SIDE: dict[int, Pixel] = {
    NOSE: (115, 60),
    LEFT_EAR: (88, 60),
    RIGHT_EAR: (88, 60),
    **{i: p for arm in (ARM_L, ARM_R) for i, p in zip(arm, [(90, 115), (90, 165), (92, 215)])},
    **{i: p for leg in (LEG_L, LEG_R) for i, p in zip(leg, [(90, 220), (90, 295), (90, 365)])},
}
BACK = {i: (FRONT_W - x, y) for i, (x, y) in FRONT.items()}
BODY_HALF, BELLY = 22, 42  # Píxeles que sobresale el cuerpo de perfil, y la barriga
BELLY_Y = 238


def _limb(canvas: np.ndarray, points: dict[int, Pixel], chain: tuple[int, ...], px: int) -> None:
    path = np.array([points[i] for i in chain], dtype=np.int32)
    cv2.polylines(canvas, [path], False, 1, px)


def _view(drawn: np.ndarray, points: dict[int, Pixel], color: tuple[int, ...]) -> CharacterView:
    h, w = drawn.shape
    pose = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    for i, (x, y) in points.items():
        pose[i] = (x / w, y / h, 0.9)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[drawn > 0] = (*color, 255)
    return CharacterView(rgba, drawn.astype(np.float32), pose, (0.0, 0.0, 1.0, 1.0))


def _standing(
    points: dict[int, Pixel], color: tuple[int, ...], *, chest: int = 38
) -> CharacterView:
    """De frente o de espaldas; `chest` es el medio ancho del tronco, en píxeles."""
    canvas = np.zeros((H, FRONT_W), dtype=np.uint8)
    cv2.circle(canvas, points[NOSE], 36, 1, -1)
    cv2.rectangle(canvas, (FRONT_W // 2 - chest, 92), (FRONT_W // 2 + chest, 245), 1, -1)
    for arm in (ARM_L, ARM_R):
        _limb(canvas, points, arm, 20)
    for leg in (LEG_L, LEG_R):
        _limb(canvas, points, leg, 34)
    return _view(canvas, points, color)


def _profile(
    color: tuple[int, ...], points: dict[int, Pixel] = SIDE, *, head_ahead: int = 0
) -> CharacterView:
    """Perfil que mira a la derecha; `head_ahead` adelanta la cabeza esos píxeles."""
    canvas = np.zeros((H, SIDE_W), dtype=np.uint8)
    cv2.circle(canvas, (90 + head_ahead, 60), 36, 1, -1)
    cv2.rectangle(canvas, (90 - BODY_HALF, 92), (90 + BODY_HALF, 380), 1, -1)
    cv2.rectangle(canvas, (90, BELLY_Y - 20), (90 + BELLY, BELLY_Y + 20), 1, -1)
    _limb(canvas, points, ARM_L, 14)
    return _view(canvas, points, color)


def _found() -> dict[str, CharacterView]:
    return {
        "front": _standing(FRONT, BLUE),
        "back": _standing(BACK, GREEN),
        "left": _profile(RED).mirrored(),  # En la hoja, el costado izquierdo mira a la izquierda
        "right": _profile(YELLOW),
    }


def _layout(view: CharacterView) -> CharacterLayout:
    return infer_character_layout(view.alpha, view.pose_keypoints)


def _build(views: CharacterViews) -> tuple[RiggedCharacterMesh, np.ndarray]:
    layout = _layout(views.front)
    body = sample_body(views.front.alpha, layout, grid_height=160)
    return build_from_views(views, views.front.alpha * 0.5, layout, body)


@pytest.fixture(scope="module")
def avatar() -> tuple[RiggedCharacterMesh, np.ndarray]:
    return _build(align_views(_found()))


# --- Separar y reconocer las vistas --------------------------------------------------------


def _sheet(figures: list[np.ndarray]) -> np.ndarray:
    """Imagen de fondo blanco con los dibujos en fila."""
    gap = np.full((H + 80, 50, 4), 255, dtype=np.uint8)
    row = [gap]
    for rgba in figures:
        cell = np.full((H + 80, rgba.shape[1], 4), 255, dtype=np.uint8)
        top = H + 40 - len(rgba)
        area = cell[top : top + len(rgba)]
        area[rgba[:, :, 3] > 0] = rgba[rgba[:, :, 3] > 0]
        row += [cell, gap]
    return np.concatenate(row, axis=1)


def test_sheet_with_horizontal_floor_line_still_separates_every_figure() -> None:
    """Una línea fina de suelo debajo de los pies no debe soldar las 4 vistas en una sola."""
    sheet = _sheet([view.rgba for view in _found().values()])
    # Línea gris de 3 px cruzando todo el ancho justo en la base de los pies
    sheet[H + 38 : H + 41, :, :3] = (180, 180, 180)
    crops = find_figures(sheet)
    assert len(crops) == 4
    for crop, color in zip(crops, (BLUE, GREEN, RED, YELLOW)):
        colors = {tuple(c) for c in sheet[crop][:, :, :3].reshape(-1, 3)} - {
            (255, 255, 255),
            (180, 180, 180),
        }
        assert colors == {color}


def test_stylized_4view_sheet_resolves_weak_profiles_and_proportional_back_hips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Si RTMPose confunde espalda estilizada con frente y falla en perfiles, silueta y contraste los separan."""
    found = _found()
    front = found["front"]
    back = found["back"]
    left = found["left"]
    right = found["right"]

    # Dar contraste facial al frente (ojos/pico) y espalda lisa sin rostro; añadir saliente frontal en perfiles.
    f_rgba = front.rgba.copy()
    cv2.circle(f_rgba, (140, 56), 6, (255, 255, 255, 255), -1)
    cv2.circle(f_rgba, (160, 56), 6, (255, 255, 255, 255), -1)
    cv2.ellipse(f_rgba, (150, 74), (16, 8), 0, 0, 360, (240, 170, 20, 255), -1)

    b_rgba = back.rgba.copy()
    b_rgba[b_rgba[:, :, 3] > 0, :3] = (20, 20, 25)

    l_rgba = left.rgba.copy()
    cv2.fillPoly(l_rgba, [np.array([[20, 70], [65, 62], [65, 78]])], (240, 170, 20, 255))
    r_rgba = right.rgba.copy()
    cv2.fillPoly(r_rgba, [np.array([[180, 70], [135, 62], [135, 78]])], (240, 170, 20, 255))

    sheet = _sheet([f_rgba, l_rgba, b_rgba, r_rgba])
    path = tmp_path / "stylized.png"
    Image.fromarray(sheet[:, :, :3]).save(path)

    # Espalda falsamente marcada como "front" y perfiles sin pose fiable (`None`).
    confused_back_pose = front.pose_keypoints.copy()
    confused_back_pose[:, 2] *= 0.45
    poses = [front.pose_keypoints, None, confused_back_pose, None]
    _fake_models(monkeypatch, poses)

    views_dict = vision._Reader(tmp_path, tmp_path).look_all(path)
    assert set(views_dict) == {"front", "left", "back", "right"}
    assert views_dict["front"].crop_box[0] < 0.25

    # Aunque la espalda sin separación de piernas parezca "solo torso", BackAlignment hereda la altura de cadera.
    from curituber.avatar.parts import L_LEG
    from curituber.avatar.view_align import BackAlignment

    f_view = views_dict["front"].finished()
    b_view = views_dict["back"].finished().mirrored()
    f_view = CharacterView(f_view.rgba, f_view.alpha, front.pose_keypoints, f_view.crop_box)
    # Quitar caderas y piernas de espalda para simular silueta cerrada atrás (falda/pingüino)
    b_flat_alpha = b_view.alpha.copy()
    ys_b = np.flatnonzero(b_flat_alpha.any(axis=1))
    b_flat_alpha[int(0.6 * (ys_b[-1] - ys_b[0])) + ys_b[0] : ys_b[-1], 70:140] = 1.0
    b_view = CharacterView(b_view.rgba, b_flat_alpha, None, b_view.crop_box)
    layout = _layout(f_view)
    assert layout.is_full_body is True
    body = sample_body(f_view.alpha, layout, grid_height=120)
    align = BackAlignment(body, f_view, layout, b_view)
    leg_uv = align.locate(L_LEG, body.parts.labels == L_LEG)
    assert float(leg_uv[:, 1].min()) < 0.72


def test_every_figure_of_a_sheet_is_found_in_order() -> None:
    sheet = _sheet([view.rgba for view in _found().values()])
    crops = find_figures(sheet)
    assert len(crops) == 4
    assert [cols.start for _, cols in crops] == sorted(cols.start for _, cols in crops)
    for crop, color in zip(crops, (BLUE, GREEN, RED, YELLOW)):
        colors = {tuple(c) for c in sheet[crop][:, :, :3].reshape(-1, 3)} - {(255, 255, 255)}
        assert colors == {color}, "un recorte no debe llevarse parte de la figura vecina"


def test_a_normal_picture_is_not_taken_for_a_sheet() -> None:
    person = _found()["front"].rgba
    pet = cv2.resize(person, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    assert find_figures(_sheet([person])) == []
    assert find_figures(_sheet([person, pet])) == []
    noisy = np.random.default_rng(3).integers(0, 255, (200, 200, 4), dtype=np.uint8)
    assert find_figures(noisy) == []


def test_each_view_is_recognised_by_its_pose() -> None:
    for kind, view in _found().items():
        assert view_kind(view.pose_keypoints, view.alpha.shape) == kind
    assert view_kind(None, (H, FRONT_W)) is None


def test_each_view_is_recognised_without_confident_hips() -> None:
    for kind, view in _found().items():
        pose = view.pose_keypoints.copy()
        pose[[LEFT_HIP, RIGHT_HIP], 2] = 0.15
        assert view_kind(pose, view.alpha.shape) == kind


def test_a_back_taken_for_a_front_is_still_used_as_the_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """RTMPose ve cara en la nuca de espaldas con detalle; con perfiles en la hoja, es la espalda."""
    found = _found()
    order = [found["front"], found["left"], found["back"], found["right"]]
    path = tmp_path / "hoja.png"
    Image.fromarray(_sheet([view.rgba for view in order])[:, :, :3]).save(path)
    poses = [view.pose_keypoints for view in order]
    poses[2] = found["front"].pose_keypoints  # Espalda vista de frente, con la misma confianza
    _fake_models(monkeypatch, poses)

    figures = vision._Reader(tmp_path, tmp_path).look_all(path)
    assert set(figures) == {"front", "left", "back", "right"}
    assert figures["front"].crop_box[0] < figures["back"].crop_box[0]
    back = figures["back"]
    assert tuple(back.rgb[back.alpha > 0.5][0]) == GREEN


def test_only_a_mirrored_front_silhouette_passes_for_a_back() -> None:
    """Un perfil o una figura más estrecha (como una vista de 3/4) no se toman por la espalda."""
    found = _found()
    front = found["front"].alpha
    narrow = cv2.resize(front, None, fx=0.65, fy=1.0, interpolation=cv2.INTER_NEAREST)
    assert vision._mirror_overlap(front, found["back"].alpha) >= vision._MIRROR_MATCH
    assert vision._mirror_overlap(front, found["left"].alpha) < vision._MIRROR_MATCH
    assert vision._mirror_overlap(front, narrow) < vision._MIRROR_MATCH


def test_views_end_up_facing_the_same_way_as_the_front() -> None:
    found = _found()
    views = align_views(found)
    assert views.count == 4
    # El brazo izquierdo del personaje cae al mismo lado de la imagen en las dos vistas.
    for joint in (LEFT_WRIST, RIGHT_WRIST):
        assert np.allclose(
            views.back.pose_keypoints[joint], views.front.pose_keypoints[joint], atol=1e-5
        )
    for side in views.sides:
        assert side.pose_keypoints[NOSE, 0] > side.pose_keypoints[LEFT_EAR, 0]
        assert side.alpha[BELLY_Y, 90 + BELLY - 5] == 1.0


def _fake_models(monkeypatch: pytest.MonkeyPatch, poses: list[np.ndarray]) -> None:
    """Sustituye los modelos: todo lo no blanco es personaje y las poses salen en orden."""
    queue = iter(poses)
    monkeypatch.setattr(
        vision,
        "segment_foreground_isnet",
        lambda rgb, *_a, **_k: (rgb.min(axis=2) < 250).astype(np.float32),
    )
    monkeypatch.setattr(vision, "estimate_reference_pose", lambda *_a, **_k: next(queue))


def test_the_front_of_a_sheet_knows_where_it_was_in_the_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Los puntos a mano se marcan sobre la hoja entera y deben caer en la figura frontal."""
    found = _found()
    views = [found["back"], found["front"]]
    sheet = _sheet([view.rgba for view in views])
    path = tmp_path / "hoja.png"
    Image.fromarray(sheet[:, :, :3]).save(path)
    _fake_models(monkeypatch, [view.pose_keypoints for view in views])

    figures = vision._Reader(tmp_path, tmp_path).look_all(path)
    assert set(figures) == {"front", "back"}
    x, y, w, h = figures["front"].crop_box
    blue_rows, blue_cols = np.nonzero((sheet[:, :, :3] == BLUE).all(axis=2))
    full_h, full_w = sheet.shape[:2]
    assert x * full_w <= blue_cols.min() and (x + w) * full_w >= blue_cols.max()
    assert y * full_h <= blue_rows.min() and (y + h) * full_h >= blue_rows.max()
    assert w < 0.6, "el recorte no puede abarcar las dos figuras"


def test_two_people_side_by_side_are_not_two_views(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    front = _found()["front"]
    path = tmp_path / "pareja.png"
    Image.fromarray(_sheet([front.rgba, front.rgba])[:, :, :3]).save(path)
    _fake_models(monkeypatch, [front.pose_keypoints] * 3)
    figures = vision._Reader(tmp_path, tmp_path).look_all(path)
    assert set(figures) == {"front"}
    assert figures["front"].crop_box[2] > 0.8, "se usa la imagen completa, como siempre"


def test_shrinking_the_cutout_keeps_the_colour_of_what_is_transparent() -> None:
    """Reducir color y opacidad juntos dejaba puntos blancos y negros en dedos y cuernos."""
    rng = np.random.default_rng(5)
    rgba = np.full((600, 600, 4), (200, 120, 60, 255), dtype=np.uint8)
    rgba[:, :, 3] = rng.integers(0, 4, (600, 600))
    rgba[200:400, 200:400, 3] = 255
    small, _ = vision._tight_crop_and_resize(rgba, max_dim=200)
    assert np.abs(small[:, :, :3].astype(int) - (200, 120, 60)).max() <= 1


# --- Volumen -------------------------------------------------------------------------------


def _metres(pixels: float) -> float:
    return pixels * _layout(_found()["front"]).meter_per_norm_y / H


def _side_profile(view: CharacterView) -> SideProfile:
    front = _found()["front"]
    return SideProfile(view, _layout(front), front.alpha)


def test_thickness_comes_from_the_profile() -> None:
    profile = _side_profile(_profile(RED))
    for y, ahead_px in ((150, BODY_HALF), (BELLY_Y, BELLY), (320, BODY_HALF)):
        ahead, behind = profile.depth_at(np.array([y / H]))
        assert ahead[0] == pytest.approx(_metres(ahead_px), abs=_metres(5))
        assert behind[0] == pytest.approx(_metres(BODY_HALF), abs=_metres(5))


def test_an_arm_stretched_forward_does_not_make_the_body_fatter() -> None:
    forward = {**SIDE, **dict(zip(ARM_L, [(90, 115), (115, 150), (150, 150)]))}
    forward.update(zip(ARM_R, [forward[i] for i in ARM_L]))
    view = _profile(RED, forward)
    cv2.line(view.alpha, (150, 150), (175, 150), 1.0, 14)  # La mano
    ahead, _ = _side_profile(view).depth_at(np.array([150 / H]))
    assert ahead[0] == pytest.approx(_metres(BODY_HALF), abs=_metres(8))


def test_the_avatar_sticks_out_as_much_as_its_profile(
    avatar: tuple[RiggedCharacterMesh, np.ndarray],
) -> None:
    positions = avatar[0].positions
    layout = _layout(_found()["front"])
    trunk = np.abs(positions[:, 0]) < 0.05
    for y, expected in ((150, BODY_HALF), (BELLY_Y, BELLY)):
        height = layout.to_world_xy(0.5, y / H)[1]
        z = positions[trunk & (np.abs(positions[:, 1] - height) < 0.02), 2]
        assert z.max() == pytest.approx(_metres(expected), abs=_metres(10))
        assert z.min() == pytest.approx(-_metres(BODY_HALF), abs=_metres(10))


def test_the_head_is_round_on_top_not_pointed(
    avatar: tuple[RiggedCharacterMesh, np.ndarray],
) -> None:
    """La cabeza dibujada es un círculo de frente y de perfil: en 3D, una esfera.

    El perfil ya redondea la coronilla; si se redondeara otra vez, acabaría en punta.
    """
    positions = avatar[0].positions
    layout = _layout(_found()["front"])
    radius = _metres(36)
    centre = layout.to_world_xy(0.5, FRONT[NOSE][1] / H)[1]
    for rise in (0.5, 0.75):
        z = positions[np.abs(positions[:, 1] - (centre + rise * radius)) < 0.01, 2]
        assert z.max() == pytest.approx(radius * np.sqrt(1.0 - rise**2), abs=0.12 * radius)


HEAD_AHEAD = 30  # Píxeles que la cabeza va por delante de los hombros, de perfil


@pytest.fixture(scope="module")
def head_ahead_avatar() -> tuple[RiggedCharacterMesh, np.ndarray]:
    """Avatar con la cabeza (una esfera) adelantada respecto a los hombros."""
    side = {**SIDE, NOSE: (SIDE[NOSE][0] + HEAD_AHEAD, SIDE[NOSE][1])}
    found = {
        **_found(),
        "left": _profile(RED, side, head_ahead=HEAD_AHEAD).mirrored(),
        "right": _profile(YELLOW, side, head_ahead=HEAD_AHEAD),
    }
    return _build(align_views(found))


@pytest.fixture(scope="module")
def head_ahead(head_ahead_avatar: tuple[RiggedCharacterMesh, np.ndarray]) -> np.ndarray:
    """Vértices del avatar con la cabeza adelantada."""
    return head_ahead_avatar[0].positions


def _head_row(positions: np.ndarray, rise: float, band: float) -> np.ndarray:
    """Vértices a la altura `rise` (en radios de la cabeza, hacia la barbilla)."""
    height = _layout(_found()["front"]).to_world_xy(0.5, (FRONT[NOSE][1] + rise * 36) / H)[1]
    return positions[np.abs(positions[:, 1] - height) < band]


def test_a_head_ahead_of_the_shoulders_keeps_its_chin(head_ahead: np.ndarray) -> None:
    """De perfil la cabeza suele ir por delante de los hombros, de donde se mide el grosor.

    La barbilla es más estrecha que la cara, pero no por eso puede hundirse: tiene que
    sobresalir lo mismo que en el perfil, o la nariz parecería un pico.
    """
    for rise in (0.3, 0.5, 0.7):  # Por debajo del centro, hacia la barbilla
        row = _head_row(head_ahead, rise, 0.01)
        z = row[np.abs(row[:, 0]) < 0.03, 2]
        # Algo menos que el perfil: la mandíbula se redondea hacia el cuello.
        expected = _metres(HEAD_AHEAD + 36 * np.sqrt(1.0 - rise**2))
        assert z.max() == pytest.approx(expected, rel=0.12)


def test_a_head_ahead_of_the_shoulders_is_round_around_its_own_centre(
    head_ahead: np.ndarray,
) -> None:
    """Lo más ancho de la cabeza (las orejas) queda en su centro, no en el plano de los hombros.

    Si no, la cara sale en punta: los cachetes caen hacia las orejas como una proa.
    """
    # A la altura de las orejas (cachete y costado) y entre la boca y la barbilla, donde la
    # mandíbula tampoco puede hundir los cachetes. `across` va en medios anchos de la fila.
    for rise, across in ((0.0, 0.6), (0.0, 0.95), (0.5, 0.6), (0.5, 0.8)):
        half = _metres(36) * np.sqrt(1.0 - rise**2)  # Medio ancho de la esfera a esa altura
        row = _head_row(head_ahead, rise, 0.006)
        near = np.abs(np.abs(row[:, 0]) - across * half) < 0.012
        depth = half * np.sqrt(1.0 - across**2)
        assert row[near, 2].max() == pytest.approx(_metres(HEAD_AHEAD) + depth, abs=_metres(4))
        assert row[near, 2].min() == pytest.approx(_metres(HEAD_AHEAD) - depth, abs=_metres(4))


def test_both_faces_of_the_head_paint_the_same_where_they_meet(
    head_ahead_avatar: tuple[RiggedCharacterMesh, np.ndarray],
) -> None:
    """En el canto se juntan la cara delantera y la trasera de la cabeza.

    Si cada una pusiera algo del color de su foto, se vería una costura a lo largo del cachete.
    """
    mesh = head_ahead_avatar[0]
    centre = _layout(_found()["front"]).to_world_xy(0.5, FRONT[NOSE][1] / H)[1]
    near_ears = np.abs(mesh.positions[:, 1] - centre) < 0.6 * _metres(36)
    rim = np.flatnonzero(
        near_ears & (mesh.normals[:, 2] == 0.0) & (np.abs(mesh.normals[:, 0]) > 0.9)
    )
    # Cada punto del canto está dos veces, una por cara: se emparejan por posición.
    keys = np.round(mesh.positions[rim] * 1e5).astype(np.int64)
    order = np.lexsort(keys.T[::-1])
    keys, rim = keys[order], rim[order]
    pair = np.all(keys[1:] == keys[:-1], axis=1)
    first, second = rim[:-1][pair], rim[1:][pair]
    assert len(first) > 8
    gap = np.abs(_colors(head_ahead_avatar, first) - _colors(head_ahead_avatar, second)).max(axis=1)
    assert np.percentile(gap, 90) < 12


def test_a_broad_chest_under_the_chin_does_not_sink_the_lower_face() -> None:
    """El redondeo hacia la mandíbula se mide con lo ancha que es la cara a esa altura.

    Con los círculos del pecho, mucho mayores, la mitad baja de la cara se redondeaba de más
    y los cachetes se hundían entre la nariz y la barbilla.
    """
    found = {
        **_found(),
        "front": _standing(FRONT, BLUE, chest=70),
        "back": _standing(BACK, GREEN, chest=70),
    }
    positions = _build(align_views(found))[0].positions
    rise = 0.7  # Cerca de la barbilla
    half = _metres(36) * np.sqrt(1.0 - rise**2)
    row = _head_row(positions, rise, 0.006)
    for across in (0.0, 0.3):
        near = np.abs(np.abs(row[:, 0]) - across * half) < 0.012
        depth = half * np.sqrt(1.0 - across**2)
        assert row[near, 2].max() == pytest.approx(depth, abs=_metres(1.5))


def test_hair_or_wings_behind_the_head_do_not_flatten_the_face() -> None:
    """Lo que asoma de perfil por detrás de la cabeza no es cabeza: la cara no se recorta."""
    sides = []
    for color in (RED, YELLOW):
        view = _profile(color)
        cv2.rectangle(view.alpha, (90 - 36 - 60, 30), (90 - 30, 90), 1.0, -1)  # Melena o alas
        sides.append(view)
    found = {**_found(), "left": sides[0].mirrored(), "right": sides[1]}
    positions = _build(align_views(found))[0].positions
    layout = _layout(found["front"])
    middle = np.abs(positions[:, 0]) < 0.03
    for rise in (0.0, 0.5):
        height = layout.to_world_xy(0.5, (FRONT[NOSE][1] + rise * 36) / H)[1]
        z = positions[middle & (np.abs(positions[:, 1] - height) < 0.01), 2]
        assert z.max() == pytest.approx(_metres(36 * np.sqrt(1.0 - rise**2)), rel=0.12)


# --- Pintura -------------------------------------------------------------------------------


def _colors(avatar: tuple[RiggedCharacterMesh, np.ndarray], chosen: np.ndarray) -> np.ndarray:
    mesh, atlas = avatar
    h, w = atlas.shape[:2]
    at = np.clip((mesh.uvs[chosen] * (w, h)).astype(int), 0, (w - 1, h - 1))
    return atlas[at[:, 1], at[:, 0], :3].astype(int)


def _share(avatar: tuple[RiggedCharacterMesh, np.ndarray], chosen: np.ndarray, color) -> float:
    assert chosen.sum() > 8
    return float((np.abs(_colors(avatar, chosen) - color).max(axis=1) < 40).mean())


def _temple(mesh: RiggedCharacterMesh, side: float) -> np.ndarray:
    """Vértices del costado de la cabeza; `side` es +1 para la izquierda del personaje."""
    ear_y = _layout(_found()["front"]).to_world_xy(0.5, FRONT[NOSE][1] / H)[1]
    return (np.abs(mesh.positions[:, 1] - ear_y) < 0.08) & (side * mesh.normals[:, 0] > 0.92)


def test_each_side_is_painted_with_its_own_view(
    avatar: tuple[RiggedCharacterMesh, np.ndarray],
) -> None:
    normals = avatar[0].normals
    assert _share(avatar, normals[:, 2] > 0.85, BLUE) > 0.95
    assert _share(avatar, normals[:, 2] < -0.85, GREEN) > 0.95
    for side, own, other in ((1.0, RED, YELLOW), (-1.0, YELLOW, RED)):
        assert _share(avatar, _temple(avatar[0], side), own) > 0.7
        assert _share(avatar, _temple(avatar[0], side), other) == 0.0


def test_both_faces_of_arms_and_legs_paint_the_same_where_they_meet(
    avatar: tuple[RiggedCharacterMesh, np.ndarray],
) -> None:
    """Fuera de la cabeza también: si no, se ve una línea recta clara/oscura en el canto."""
    mesh = avatar[0]
    neck = _layout(_found()["front"]).to_world_xy(0.5, 92 / H)[1]
    rim = np.flatnonzero((mesh.normals[:, 2] == 0.0) & (mesh.positions[:, 1] < neck))
    # Cada punto del canto está dos veces, una por cara: se emparejan por posición.
    keys = np.round(mesh.positions[rim] * 1e5).astype(np.int64)
    order = np.lexsort(keys.T[::-1])
    keys, rim = keys[order], rim[order]
    pair = np.all(keys[1:] == keys[:-1], axis=1)
    first, second = rim[:-1][pair], rim[1:][pair]
    assert len(first) > 50
    gap = np.abs(_colors(avatar, first) - _colors(avatar, second)).max(axis=1)
    assert np.percentile(gap, 90) < 12


def test_a_darker_back_view_takes_the_light_of_the_front() -> None:
    """Cada vista sale con su exposición: la espalda se iguala al frente si es lo mismo."""
    darker = tuple(round(0.85 * c) for c in BLUE)
    found = {**_found(), "back": _standing(BACK, darker)}
    avatar = _build(align_views(found))
    back = avatar[0].normals[:, 2] < -0.85
    assert np.abs(_colors(avatar, back).mean(axis=0) - BLUE).max() < 10


def test_views_are_only_matched_when_their_estimates_agree() -> None:
    rng = np.random.default_rng(3)
    front = rng.uniform(40, 220, (200, 3)).astype(np.float32)
    assert light_gain([(front, front * 0.9)] * 3) == pytest.approx(1 / 0.9, rel=1e-3)
    # Cada parte dice una cosa: las parejas no muestran lo mismo y no se toca la vista.
    assert light_gain([(front, front * k) for k in (0.6, 1.0, 1.4)]) == 1.0
    # Otro matiz no es otra exposición: un rojo no se iguala a un azul.
    reds = np.array([200.0, 60.0, 60.0]) + rng.uniform(-10, 10, (200, 3))
    assert light_gain([(reds, reds[:, ::-1] * 0.9)] * 3) == 1.0


def test_the_back_view_is_matched_bone_by_bone() -> None:
    """Aunque la IA dibuje los brazos más alzados de espaldas, cada detalle cae en su sitio."""
    raised = {**BACK, **dict(zip(ARM_L, [BACK[LEFT_SHOULDER], (62, 128), (20, 138)]))}
    back = _standing(raised, GREEN)
    glove, emblem = (250, 120, 250), (250, 250, 250)
    cv2.circle(back.rgba, raised[LEFT_WRIST], 14, (*glove, 255), -1)
    cv2.rectangle(back.rgba, (135, 150), (165, 170), (*emblem, 255), -1)
    avatar = _build(align_views({**_found(), "back": back}))
    mesh = avatar[0]
    behind = mesh.normals[:, 2] < -0.85

    x, y, _ = mesh.joint_positions["leftHand"]
    hand, other_hand = (
        behind & (np.hypot(*(mesh.positions[:, :2] - (cx, y)).T) < 0.04) for cx in (x, -x)
    )
    assert _share(avatar, hand, glove) > 0.8
    assert _share(avatar, other_hand, glove) == 0.0

    for row, expected in ((160, 1.0), (205, 0.0)):
        height = _layout(_found()["front"]).to_world_xy(0.5, row / H)[1]
        spot = behind & (np.hypot(*(mesh.positions[:, :2] - (0.0, height)).T) < 0.03)
        assert _share(avatar, spot, emblem) == pytest.approx(expected, abs=0.1)


def test_back_view_without_confident_hips_keeps_feet_at_the_bottom() -> None:
    """Sin cadera fiable en la espalda, las rodillas/tobillos siguen dando escala de cuerpo entero."""
    back = _standing(BACK, GREEN)
    back.rgba[330:, :, :3] = np.where(back.rgba[330:, :, 3:4] > 0, YELLOW, 0)
    back.pose_keypoints[[LEFT_HIP, RIGHT_HIP, LEFT_ELBOW, RIGHT_ELBOW], 2] = 0.15

    back_layout = _layout(back)
    assert back_layout.is_full_body
    assert back_layout.hip_y < 0.5 * (back_layout.kn_l[1] + back_layout.kn_r[1])

    avatar = _build(align_views({**_found(), "back": back}))
    mesh = avatar[0]
    behind = mesh.normals[:, 2] < -0.85
    hip_y = _layout(_found()["front"]).to_world_xy(0.5, FRONT[LEFT_HIP][1] / H)[1]
    pelvis = (
        behind
        & (np.abs(mesh.positions[:, 1] - hip_y) < 0.06)
        & (np.abs(mesh.positions[:, 0]) < 0.10)
    )
    assert _share(avatar, pelvis, GREEN) > 0.9
    assert _share(avatar, pelvis, YELLOW) == 0.0


def test_missing_views_are_replaced_and_announced() -> None:
    found = _found()
    views = {kind: found[kind] for kind in ("front", "right")}
    avatar = _build(align_views(views))
    assert _share(avatar, _temple(avatar[0], 1.0), YELLOW) > 0.7, "vale el otro perfil"
    assert _share(avatar, avatar[0].normals[:, 2] < -0.85, GREEN) == 0.0

    assert "espaldas" in " ".join(review_views(align_views(views)))
    two = {kind: found[kind] for kind in ("front", "back")}
    assert "perfil" in " ".join(review_views(align_views(two)))
    assert np.isfinite(_build(align_views(two))[0].positions).all()
    assert review_views(align_views({"front": found["front"]})) == []
    assert review_views(align_views(found)) == []


def test_steep_areas_get_more_texture_and_the_drawing_does_not_move() -> None:
    xx, yy = np.meshgrid(np.arange(40.0), np.arange(30.0))
    mask = np.hypot(xx - 20, yy - 15) < 12
    dome = np.sqrt(np.maximum(0.0, 144.0 - (xx - 20) ** 2 - (yy - 15) ** 2))
    flat, steep = unfold(mask, dome * 0.0, 4.0), unfold(mask, dome * 2.0, 4.0)
    assert steep.grid_col.shape[1] > 1.3 * flat.grid_col.shape[1]
    for chart in (flat, steep):
        for field in (xx, yy):
            spread = chart.spread(field)
            col, row = np.rint(chart.texel_xy - 0.5).astype(int).T
            row, col = np.clip(row, 0, len(spread) - 1), np.clip(col, 0, spread.shape[1] - 1)
            assert np.abs(spread[row, col] - field[mask]).max() < 0.5


def test_avatar_from_views_is_a_valid_mesh(avatar: tuple[RiggedCharacterMesh, np.ndarray]) -> None:
    mesh, atlas = avatar
    assert np.isfinite(mesh.positions).all()
    assert mesh.indices.max() < len(mesh.positions)
    assert np.allclose(mesh.weights.sum(axis=1), 1.0, atol=1e-3)
    assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-3)
    assert mesh.uvs.min() >= 0.0 and mesh.uvs.max() <= 1.0
    assert max(atlas.shape) <= 4096

    # Toda la costura frente/espalda debe muestrear alpha=255 (sin grietas ni halos en el canto).
    h, w = atlas.shape[:2]
    rim = (np.abs(mesh.positions[:, 2]) < 0.002) & (np.abs(mesh.normals[:, 2]) < 0.10)
    assert int(rim.sum()) > 50
    at = np.clip((mesh.uvs[rim] * (w, h)).astype(int), 0, (w - 1, h - 1))
    assert int(atlas[at[:, 1], at[:, 0], 3].min()) == 255


def test_chin_detector_finds_profile_overhang_and_head_is_welded_to_torso(
    avatar: tuple[RiggedCharacterMesh, np.ndarray],
) -> None:
    from curituber.avatar.side_profile import refine_chin_from_profiles

    found = _found()
    front = found["front"]
    layout = _layout(front)
    refined = refine_chin_from_profiles(layout, front.alpha, (found["right"],))
    sh_y = 0.5 * (layout.sh_l[1] + layout.sh_r[1])
    assert layout.nose_xy[1] < refined.chin_y <= refined.neck_y <= sh_y

    # Cabeza y torso comparten triángulos a través del cuello (sin corte que abra huecos).
    mesh = avatar[0]
    neck_y = mesh.joint_positions["neck"][1]
    tris = mesh.indices.reshape(-1, 3)
    ys = mesh.positions[tris, 1]
    center = np.abs(mesh.positions[tris, 0]).max(axis=1) < 0.08
    crosses_neck = center & (ys.min(axis=1) < neck_y) & (ys.max(axis=1) > neck_y)
    assert int(crosses_neck.sum()) > 10
