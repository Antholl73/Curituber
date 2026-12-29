"""Importación de una imagen: recorte, pose, correcciones a mano, avisos y memoria."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

from curituber.app.points_model import PointsModel
from curituber.assets.models import ModelSpec, fetch_model
from curituber.avatar import (
    compute_avatar_cache_path,
    propose_points,
    reference_pose,
    store_points,
)
from curituber.avatar.advice import review_import
from curituber.avatar.body_grid import sample_body
from curituber.avatar.landmarks import infer_character_layout
from curituber.avatar.matting import (
    flat_background_color,
    recover_flat_bg_attached,
    repair_interior,
)
from curituber.avatar.pose_points import EDITABLE_POINTS, apply_manual, to_manual
from curituber.core.topology import (
    LEFT_EYE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from test_avatar_parts import POSE, _keypoints, _silhouette

NO_BONES = np.zeros((0, 2), dtype=int)


# --- Recorte -------------------------------------------------------------------------------


def _ring_on_white() -> tuple[np.ndarray, np.ndarray]:
    """Figura oscura sobre blanco con un hueco blanco en medio: ¿placa o fondo?"""
    rgb = np.full((200, 200, 3), 255, dtype=np.uint8)
    alpha = np.zeros((200, 200), dtype=np.float32)
    rgb[40:160, 40:160] = 60
    alpha[40:160, 40:160] = 1.0
    rgb[80:120, 80:120] = 255
    alpha[80:120, 80:120] = 0.02
    return rgb, alpha


def test_white_gap_next_to_the_body_stays_open() -> None:
    rgb, alpha = _ring_on_white()
    fixed = repair_interior(rgb, alpha, flat_background_color(rgb), NO_BONES)
    assert fixed[100, 100] < 0.1
    assert fixed[60, 60] == 1.0 and fixed[5, 5] == 0.0


def test_white_plate_crossed_by_a_bone_is_recovered() -> None:
    rgb, alpha = _ring_on_white()
    bone = np.array([[x, 100] for x in range(50, 150)])
    assert repair_interior(rgb, alpha, flat_background_color(rgb), bone)[100, 100] == 1.0


def test_white_belly_inside_torso_is_recovered_by_pose_bones() -> None:
    rgb, alpha = _ring_on_white()
    pose = _keypoints()
    # Hombros arriba del hueco (y=70) y caderas debajo (y=130) en la imagen 200x200.
    pose[:, 2] = 0.0
    pose[LEFT_SHOULDER] = (0.65, 0.35, 0.9)
    pose[RIGHT_SHOULDER] = (0.35, 0.35, 0.9)
    pose[LEFT_HIP] = (0.62, 0.65, 0.9)
    pose[RIGHT_HIP] = (0.38, 0.65, 0.9)
    bones = reference_pose.bone_pixels(pose, alpha.shape)
    fixed = repair_interior(rgb, alpha, flat_background_color(rgb), bones)
    assert fixed[100, 100] == 1.0
    assert fixed[5, 5] == 0.0


def _face_on_white() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cabeza oscura con dos ojos blancos del color del fondo, sobre un cuerpo; y su pose."""
    rgb = np.full((200, 200, 3), 255, dtype=np.uint8)
    alpha = np.zeros((200, 200), dtype=np.float32)
    rgb[20:80, 70:130] = 30  # Cabeza
    rgb[80:190, 50:150] = 30  # Cuerpo
    alpha[20:190, 50:150] = 1.0
    for x0 in (80, 106):  # Ojos (14x14 = 0,5 % de la imagen: no son motas)
        rgb[40:54, x0 : x0 + 14] = 255
        alpha[40:54, x0 : x0 + 14] = 0.02
    rgb[120:150, 92:108] = 255  # Hueco real del cuerpo, por debajo de los hombros
    alpha[120:150, 92:108] = 0.02
    pose = _keypoints()
    pose[:, 2] = 0.0
    pose[NOSE] = (0.5, 0.3, 0.9)
    pose[LEFT_EYE] = (0.565, 0.235, 0.9)
    pose[RIGHT_EYE] = (0.435, 0.235, 0.9)
    pose[LEFT_SHOULDER] = (0.7, 0.42, 0.9)
    pose[RIGHT_SHOULDER] = (0.3, 0.42, 0.9)
    return rgb, alpha, pose


def test_white_eyes_inside_the_head_are_kept_but_body_gaps_stay_open() -> None:
    """Los ojos del color del fondo no son agujeros: si lo fueran, la cara se hundiría."""
    rgb, alpha, pose = _face_on_white()
    head = reference_pose.head_box(pose, alpha.shape)
    assert head is not None and head[3] < 120  # Termina en los hombros
    bones = np.zeros((0, 2), dtype=int)
    fixed = repair_interior(rgb, alpha, flat_background_color(rgb), bones, head=head)
    assert fixed[46, 86] == 1.0 and fixed[46, 112] == 1.0
    assert fixed[135, 100] < 0.1
    assert repair_interior(rgb, alpha, flat_background_color(rgb), bones)[46, 86] < 0.1


def _arm_holding_a_stick() -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Brazo gris con un brillo blanco dentro y un palo agarrado al lado; y el hueso del brazo.

    El brillo y el hueco entre brazo y palo son del color del fondo y están encerrados.
    """
    rgb = np.full((200, 200, 3), 255, dtype=np.uint8)
    rgb[20:180, 30:71] = 90  # Brazo, con el hueso en x = 50
    rgb[20:180, 81:87] = 60  # Palo
    rgb[20:30, 71:81] = 60  # Arriba y abajo, el palo toca el brazo
    rgb[166:180, 71:81] = 60
    rgb[150:190, 140:195] = 40  # Otra parte del cuerpo, lejos
    alpha = (rgb.min(axis=2) < 200).astype(np.float32)
    rgb[60:140, 34:45] = 255  # Brillo dentro del brazo, a un lado del hueso
    alpha[60:140, 34:45] = 0.02
    return rgb, alpha, [(np.array([50.0, 25.0]), np.array([50.0, 175.0]))]


def test_a_highlight_inside_an_arm_is_kept_but_the_gap_beside_it_stays_open() -> None:
    """Un brillo del color del fondo dentro del brazo es brazo: abierto, el brazo sale pellizcado."""
    rgb, alpha, limbs = _arm_holding_a_stick()
    background = flat_background_color(rgb)
    fixed = repair_interior(rgb, alpha, background, NO_BONES, limbs=limbs)
    assert fixed[100, 39] == 1.0
    assert fixed[100, 76] < 0.1, "el hueco entre el brazo y el palo no es del brazo"
    assert repair_interior(rgb, alpha, background, NO_BONES)[100, 39] < 0.1


def test_limbs_come_from_confident_arm_and_leg_joints() -> None:
    pose = _keypoints()
    limbs = reference_pose.limb_segments(pose, (200, 100))
    assert len(limbs) == 8
    start, _ = limbs[0]
    assert np.allclose(start, pose[LEFT_SHOULDER, :2] * (99, 199))
    pose[LEFT_KNEE, 2] = 0.0
    assert len(reference_pose.limb_segments(pose, (200, 100))) == 6
    assert reference_pose.limb_segments(None, (200, 100)) == []


def test_head_box_needs_a_face_above_the_shoulders() -> None:
    _, alpha, pose = _face_on_white()
    assert reference_pose.head_box(None, alpha.shape) is None
    no_face = pose.copy()
    no_face[[NOSE, LEFT_EYE, RIGHT_EYE], 2] = 0.0
    assert reference_pose.head_box(no_face, alpha.shape) is None
    upside_down = pose.copy()
    upside_down[[LEFT_SHOULDER, RIGHT_SHOULDER], 1] = 0.1
    assert reference_pose.head_box(upside_down, alpha.shape) is None


def test_busy_background_is_not_mistaken_for_a_flat_one() -> None:
    noise = np.random.default_rng(7).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    assert flat_background_color(noise) is None


def test_recover_flat_bg_attached_rescues_feet_without_filling_gaps() -> None:
    """Pies de color sólido borrados por IS-Net se recuperan; huecos blancos siguen abiertos."""
    rgb = np.full((120, 100, 3), 255, dtype=np.uint8)
    alpha = np.zeros((120, 100), dtype=np.float32)
    rgb[20:90, 35:65] = (15, 15, 15)
    alpha[20:90, 35:65] = 1.0
    rgb[30:70, 74:84] = (15, 15, 15)
    alpha[30:70, 74:84] = 1.0
    rgb[90:108, 30:48] = (230, 110, 15)
    rgb[90:108, 52:70] = (230, 110, 15)

    bg = flat_background_color(rgb)
    assert bg is not None
    out = recover_flat_bg_attached(rgb, alpha, bg)
    assert float(out[98, 38]) == pytest.approx(1.0)
    assert float(out[98, 60]) == pytest.approx(1.0)
    assert float(out[50, 69]) == pytest.approx(0.0)


def test_decontaminate_edges_removes_opaque_white_halo_on_flat_background() -> None:
    from curituber.avatar.matting import decontaminate_edges

    rgb = np.full((80, 80, 3), 255, dtype=np.uint8)
    alpha = np.zeros((80, 80), dtype=np.float32)
    # Bloque oscuro (40, 30, 25) rodeado por un halo blanco de 3 px que IS-Net dejó opaco (alpha=0.95).
    alpha[15:65, 15:65] = 0.95
    rgb[18:62, 18:62] = (40, 30, 25)
    # Detalle blanco genuino en el interior (ej. camisa/ojo): debe mantenerse blanco.
    rgb[34:46, 34:46] = (250, 250, 250)

    cleaned = decontaminate_edges(rgb, alpha, background=np.array([255, 255, 255]))
    assert int(cleaned[16, 40].max()) < 90  # Halo blanco exterior reemplazado por el color oscuro
    assert int(cleaned[40, 40].min()) > 235  # Blanco interior intacto


# --- Pose ----------------------------------------------------------------------------------


def test_pose_peaks_come_back_to_image_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un pico en el mapa del modelo debe volver al mismo píxel de la imagen."""
    alpha = np.zeros((300, 200), dtype=np.float32)
    alpha[30:270, 40:160] = 1.0
    warp = reference_pose._crop_transform(alpha)
    wrist, shoulder = np.array([60.0, 200.0]), np.array([120.0, 90.0])
    coco = {9: wrist, 5: shoulder}  # Muñeca y hombro izquierdos en COCO

    def fake_model(_path: Path, tensor: np.ndarray, **_: object) -> list[np.ndarray]:
        x, y = np.zeros((2, 17, 384), np.float32), np.zeros((2, 17, 512), np.float32)
        for joint, pixel in coco.items():
            cx, cy = np.rint((warp[0, 0] * pixel + warp[:, 2]) * 2.0).astype(int)
            mirrored = reference_pose._COCO_MIRROR[joint]
            x[0, joint, cx] = x[1, mirrored, 382 - cx] = 0.8
            y[0, joint, cy] = y[1, mirrored, cy] = 0.8
        return [x, y]

    monkeypatch.setattr(reference_pose, "run_once", fake_model)
    rgb = np.full((300, 200, 3), 90, dtype=np.uint8)
    pose = reference_pose.estimate_reference_pose(rgb, alpha, Path("sin-modelo"))
    assert pose is not None
    assert np.allclose(pose[LEFT_WRIST, :2] * (200, 300), wrist, atol=1.0)
    assert np.allclose(pose[LEFT_SHOULDER, :2] * (200, 300), shoulder, atol=1.0)
    assert pose[LEFT_WRIST, 2] == pytest.approx(0.8)
    assert pose[RIGHT_WRIST, 2] == 0.0


# --- Puntos a mano -------------------------------------------------------------------------


def test_manual_points_survive_the_crop_and_hidden_ones_are_dropped() -> None:
    crop = (0.25, 0.10, 0.50, 0.80)
    pose = _keypoints()
    manual = to_manual(pose, crop)
    assert np.allclose(apply_manual(pose, crop, manual)[:, :2], pose[:, :2], atol=1e-6)

    manual["codo izq"] = (0.5, 0.5)
    manual["tobillo der"] = None
    merged = apply_manual(pose, crop, manual)
    assert merged[EDITABLE_POINTS["codo izq"]] == pytest.approx((0.5, 0.5, 1.0))
    assert merged[EDITABLE_POINTS["tobillo der"], 2] == 0.0


def test_saving_points_rebuilds_the_avatar_and_is_remembered(tmp_path: Path) -> None:
    image = tmp_path / "hero.png"
    Image.new("RGB", (8, 8), "red").save(image)
    before = compute_avatar_cache_path(image, tmp_path)
    points = to_manual(_keypoints(), (0.0, 0.0, 1.0, 1.0))
    points.update({"ojo izq": None, "ojo der": None, "boca": None})  # Cara ya decidida
    store_points(image, points, tmp_path)
    assert compute_avatar_cache_path(image, tmp_path) != before
    assert propose_points(image, cache_dir=tmp_path) == points


def test_points_saved_before_the_eye_boxes_get_them_from_the_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curituber.avatar import pipeline

    image = tmp_path / "hero.png"
    Image.new("RGB", (8, 8), "red").save(image)
    saved = to_manual(_keypoints(), (0.0, 0.0, 1.0, 1.0))
    saved["boca"] = (0.5, 0.2)  # Decidida a mano, pero sin tamaño ni ojos (versión anterior)
    store_points(image, saved, tmp_path)

    detected = {
        "ojo izq": (0.55, 0.1),
        "ojo izq tam": (0.02, 0.01),
        "ojo der": None,
        "boca": (0.9, 0.9),  # Distinta de la guardada: no debe pisarla
        "boca tam": (0.03, 0.012),
        "nariz": (0.1, 0.1),
    }
    monkeypatch.setattr(pipeline, "_detect_points", lambda *a, **k: dict(detected))
    merged = propose_points(image, cache_dir=tmp_path)
    assert merged["boca"] == (0.5, 0.2) and merged["boca tam"] == (0.03, 0.012)
    assert merged["ojo izq"] == (0.55, 0.1) and merged["ojo izq tam"] == (0.02, 0.01)
    assert merged["ojo der"] is None and "ojo der tam" not in merged
    assert merged["nariz"] == saved["nariz"]  # El cuerpo guardado no se toca

    # Una vez guardados con los ojos, ya no se vuelve a detectar nada.
    store_points(image, merged, tmp_path)
    monkeypatch.setattr(pipeline, "_detect_points", lambda *a, **k: pytest.fail("no debe detectar"))
    assert propose_points(image, cache_dir=tmp_path) == merged


def test_editor_drags_one_point_and_right_click_hides_it() -> None:
    model = PointsModel(to_manual(_keypoints(), (0.0, 0.0, 1.0, 1.0)))
    x, y = model.position["muneca izq"]
    model.update(x, y, left=True, right=False)
    model.update(0.95, 0.05, left=True, right=False)
    model.update(0.95, 0.05, left=False, right=False)
    assert model.result()["muneca izq"] == (0.95, 0.05)

    for _ in range(3):  # Mantener pulsado no debe parpadear
        model.update(0.95, 0.05, left=False, right=True)
    assert model.result()["muneca izq"] is None
    model.update(0.95, 0.05, left=False, right=False)
    model.update(0.95, 0.05, left=False, right=True)
    assert model.result()["muneca izq"] == (0.95, 0.05)


def test_editor_hand_zoom_mode_edits_and_persists_finger_tips(tmp_path: Path) -> None:
    from curituber.avatar.pose_points import hand_guides_in_crop

    pts = to_manual(_keypoints(), (0.0, 0.0, 1.0, 1.0))
    pts.update({"ojo izq": None, "ojo der": None, "boca": None})  # Cara ya decidida
    pts["indice izq"] = (0.82, 0.62)
    pts["base indice izq"] = (0.78, 0.59)
    pts["base pulgar izq"] = (0.76, 0.56)
    pts["medio pulgar izq"] = (0.78, 0.53)
    pts["pulgar izq"] = (0.80, 0.50)
    model = PointsModel(pts)
    assert model.mode == "body" and model.viewport() == (0.0, 0.0, 1.0, 1.0)

    assert model.cycle_mode() == "left_hand"
    # Muñeca + 11 puntos de dedos (base+punta en 4 dedos y base+medio+punta en pulgar).
    assert len(model.active_points()) == 12
    _, _, vw, vh = model.viewport(1.0)
    assert vw < 0.6 and vh < 0.6  # Vista con zoom real sobre la mano izquierda
    model.update(0.82, 0.62, left=True, right=False, pick_radius=0.04)
    model.update(0.85, 0.66, left=True, right=False, pick_radius=0.04)
    model.update(0.85, 0.66, left=False, right=False, pick_radius=0.04)
    model.update(0.78, 0.53, left=True, right=False, pick_radius=0.04)
    model.update(0.79, 0.52, left=True, right=False, pick_radius=0.04)
    model.update(0.79, 0.52, left=False, right=False, pick_radius=0.04)

    saved = model.result()
    assert saved["indice izq"] == (0.85, 0.66)
    assert saved["medio pulgar izq"] == (0.79, 0.52)
    img = tmp_path / "char.png"
    Image.new("RGB", (8, 8), "red").save(img)
    store_points(img, saved, tmp_path)
    reloaded = propose_points(img, cache_dir=tmp_path)
    assert reloaded["indice izq"] == pytest.approx((0.85, 0.66))
    assert reloaded["base indice izq"] == pytest.approx((0.78, 0.59))
    assert reloaded["medio pulgar izq"] == pytest.approx((0.79, 0.52))
    guides = hand_guides_in_crop(reloaded, (0.25, 0.0, 0.50, 1.0))
    assert guides["left"]["Index"]["tip"] == pytest.approx((1.0, 0.66))
    assert set(guides["left"]["Thumb"]) == {"base", "mid", "tip"}
    assert set(guides["left"]["Index"]) == {"base", "tip"}


def test_editor_locked_zoom_sheet_anchoring_and_precision_controls() -> None:
    """El zoom queda fijo al arrastrar, mantiene aspecto 1:1 y ancla puntos faltantes al personaje."""
    # Hoja ancha (16:9) con personaje frontal a la izquierda (x ≈ 0.16) y extremidades faltantes.
    sparse_sheet_pts = {
        "nariz": (0.16, 0.16),
        "menton": (0.16, 0.22),
        "hombro izq": (0.21, 0.28),
        "hombro der": (0.11, 0.28),
        "cadera izq": (0.19, 0.52),
        "cadera der": (0.13, 0.52),
        # Muñecas y codos faltantes: deben anclarse junto al personaje izquierdo, NO en x=0.72.
    }
    model = PointsModel(sparse_sheet_pts, image_aspect=16.0 / 9.0)
    assert model.position["muneca izq"][0] < 0.35
    assert model.position["muneca der"][0] < 0.25

    # Entrar a zoom de mano izquierda fija la cámara: arrastrar un dedo NO debe mover viewport().
    assert model.cycle_mode() == "left_hand"
    locked_box = model.viewport(16.0 / 9.0)
    assert locked_box[2] == pytest.approx(locked_box[3], abs=1e-4)  # Sin estiramiento 1:1
    wx, wy = model.position["muneca izq"]
    assert locked_box[0] <= wx <= locked_box[0] + locked_box[2]
    assert locked_box[1] <= wy <= locked_box[1] + locked_box[3]

    # Activar y arrastrar la punta del índice con offset suave (`keep_offset=True`): la cámara no se mueve.
    ix, iy = model.position["indice izq"]
    model.update(
        ix + 0.005,
        iy + 0.005,
        left=True,
        right=False,
        pick_radius=26.0,
        scale_xy=(1200.0, 1200.0),
        keep_offset=True,
    )
    assert model.position["indice izq"] == pytest.approx(
        (ix, iy), abs=1e-6
    )  # No salta al hacer clic
    model.update(
        ix + 0.025,
        iy + 0.015,
        left=True,
        right=False,
        pick_radius=26.0,
        scale_xy=(1200.0, 1200.0),
        keep_offset=True,
    )
    model.update(
        ix + 0.025,
        iy + 0.015,
        left=False,
        right=False,
        pick_radius=26.0,
        scale_xy=(1200.0, 1200.0),
        keep_offset=True,
    )
    assert model.position["indice izq"] == pytest.approx((ix + 0.02, iy + 0.01), abs=1e-5)
    assert model.viewport(16.0 / 9.0) == locked_box

    # Zoom manual y paneo funcionan sin mover puntos.
    before_pan = dict(model.position)
    model.zoom_at(wx, wy, 0.7)
    zoomed = model.viewport()
    assert zoomed[2] < locked_box[2]
    model.pan(0.02, 0.01)
    assert model.viewport() != zoomed
    assert model.position == before_pan
    model.reset_view()
    assert model.viewport()[2] == pytest.approx(locked_box[2], abs=1e-4)

    # Render sin deformar tanto en ventana panorámica como en ventana estirada (tiling WM)
    from curituber.app.points_editor import _render_view

    full_rgb = np.full((540, 960, 3), 128, dtype=np.uint8)
    canvas, rect = _render_view(
        full_rgb, model, model.viewport(), (700, 900), hover_name="indice izq"
    )
    assert canvas.shape == (900, 700, 3)
    assert rect[2] > 0 and rect[3] > 0


# --- Avisos --------------------------------------------------------------------------------


def _notes(alpha: np.ndarray, pose: np.ndarray | None) -> str:
    layout = infer_character_layout(alpha, pose)
    parts = sample_body(alpha, layout, grid_height=120).parts
    return " ".join(review_import(alpha, layout, parts))


def test_good_image_gives_no_warnings() -> None:
    assert _notes(_silhouette(), _keypoints()) == ""


def test_each_problem_has_its_own_warning() -> None:
    alpha = _silhouette()
    assert "cuerpo humano" in _notes(alpha, None)
    assert "cuerpo humano" in _notes(alpha, _keypoints() * (1.0, 1.0, 0.2))

    no_arm = _keypoints()
    no_arm[EDITABLE_POINTS["codo der"], 2] = 0.0
    assert "brazo derecho" in _notes(alpha, no_arm)

    sitting = {**POSE, LEFT_KNEE: (225, 250), RIGHT_KNEE: (75, 250)}
    assert "sentado" in _notes(_silhouette(sitting), _keypoints(sitting))
    assert "recorte" in _notes(np.where(alpha > 0, 0.6, 0.0).astype(np.float32), _keypoints())


# --- Modelos y memoria ---------------------------------------------------------------------


def _zipped_model(folder: Path, sha256: str) -> ModelSpec:
    archive = folder / "paquete.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("otra/cosa.txt", "ignorar")
        zf.writestr("2024/x/end2end.onnx", b"pesos")
    return ModelSpec(
        key="demo",
        filename="demo.onnx",
        url=archive.as_uri(),
        group="oneshot",
        description="Modelo de prueba",
        archive_member="end2end.onnx",
        sha256=sha256,
    )


def test_zipped_model_keeps_only_the_verified_file(tmp_path: Path) -> None:
    dest = tmp_path / "out" / "demo.onnx"
    fetch_model(_zipped_model(tmp_path, hashlib.sha256(b"pesos").hexdigest()), dest)
    assert dest.read_bytes() == b"pesos"
    assert [p.name for p in dest.parent.iterdir()] == ["demo.onnx"]


def test_tampered_model_is_rejected(tmp_path: Path) -> None:
    dest = tmp_path / "out" / "demo.onnx"
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_model(_zipped_model(tmp_path, "0" * 64), dest)
    assert not dest.exists()


def test_live_mode_does_not_load_the_import_machinery() -> None:
    """Al transmitir no puede cargarse ONNX ni el constructor de mallas: es RAM perdida."""
    code = (
        "import sys, curituber.app.cli;"
        "bad = {'onnxruntime', 'scipy.sparse.csgraph', 'curituber.avatar.builder'};"
        "sys.exit(', '.join(bad & set(sys.modules)) or 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
