"""Reparto del personaje en huesos: cada zona del dibujo debe moverse con lo que le toca.

Las pruebas miran la malla final (qué hueso mueve cada punto de la imagen), no cómo se
calcula, para que sirvan aunque cambie el método de reparto.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from curituber.avatar.character import build_rigged_character_mesh
from curituber.avatar.landmarks import infer_character_layout
from curituber.avatar.mesh_builder import RiggedCharacterMesh
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.retarget.skeleton import CANONICAL_BONES

W, H = 300, 400
Pixel = tuple[int, int]

# Agachado, con una espada en alto que cruza por encima de la cabeza.
POSE: dict[int, Pixel] = {
    NOSE: (150, 100),
    LEFT_SHOULDER: (178, 140),
    RIGHT_SHOULDER: (122, 140),
    LEFT_ELBOW: (215, 185),
    LEFT_WRIST: (235, 235),
    RIGHT_ELBOW: (75, 128),
    RIGHT_WRIST: (70, 70),
    LEFT_HIP: (166, 240),
    RIGHT_HIP: (134, 240),
    LEFT_KNEE: (225, 290),
    RIGHT_KNEE: (75, 290),
    LEFT_ANKLE: (220, 370),
    RIGHT_ANKLE: (80, 370),
}
SWORD_TIP: Pixel = (235, 36)
RIGHT_THIGH: Pixel = (88, 283)
HEAD_TOP: Pixel = (150, 78)


def _silhouette(points: dict[int, Pixel] = POSE) -> np.ndarray:
    canvas = np.zeros((H, W), dtype=np.uint8)

    def limb(chain: tuple[int, ...], thickness: int) -> None:
        path = np.array([points[i] for i in chain], dtype=np.int32)
        cv2.polylines(canvas, [path], False, 1, thickness)

    cv2.circle(canvas, points[NOSE], 34, 1, -1)
    cv2.rectangle(canvas, (118, 132), (182, 246), 1, -1)
    limb((LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), 18)
    limb((RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST), 18)
    limb((LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), 30)
    limb((RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE), 30)
    cv2.line(canvas, (66, 60), SWORD_TIP, 1, 8)
    return canvas.astype(np.float32)


def _keypoints(points: dict[int, Pixel] = POSE) -> np.ndarray:
    pose = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    for idx, (x, y) in points.items():
        pose[idx] = (x / W, y / H, 0.9)
    return pose


def _mesh(points: dict[int, Pixel] = POSE) -> RiggedCharacterMesh:
    alpha = _silhouette(points)
    layout = infer_character_layout(alpha, _keypoints(points))
    return build_rigged_character_mesh(alpha, alpha * 0.5, layout, grid_height=120)


def _vertices_at(mesh: RiggedCharacterMesh, pixel: Pixel) -> np.ndarray:
    """Vértices de la cara frontal dibujados con ese píxel de la imagen."""
    uv = np.array([0.5 * pixel[0] / W, pixel[1] / H])
    distance = np.hypot(*((mesh.uvs - uv) * (2 * W, H)).T)
    return np.flatnonzero((distance < 5.0) & (mesh.normals[:, 2] > 0.0))


def _main_bones(mesh: RiggedCharacterMesh, pixel: Pixel) -> set[str]:
    found = _vertices_at(mesh, pixel)
    assert len(found), f"no hay malla en {pixel}"
    strongest = mesh.weights[found].argmax(axis=1)
    return {CANONICAL_BONES[j] for j in mesh.joints[found, strongest]}


@pytest.fixture(scope="module")
def mesh() -> RiggedCharacterMesh:
    return _mesh()


def test_raised_sword_moves_with_the_hand_that_holds_it(mesh: RiggedCharacterMesh) -> None:
    assert _main_bones(mesh, SWORD_TIP) == {"rightHand"}
    assert _main_bones(mesh, HEAD_TOP) <= {"neck", "head"}


def test_shoulders_and_trapezius_stay_anchored_to_chest_not_neck(mesh: RiggedCharacterMesh) -> None:
    """Al girar o ladear la cabeza, hombros y trapecios (|x| ancho) deben seguir al pecho."""
    neck_j = CANONICAL_BONES.index("neck")
    head_j = CANONICAL_BONES.index("head")
    chest_j = CANONICAL_BONES.index("chest")

    sh_x = abs(mesh.joint_positions["leftUpperArm"][0])
    sh_y = mesh.joint_positions["leftUpperArm"][1]
    neck_y = mesh.joint_positions["neck"][1]

    # Zona de hombros y trapecios debajo del mentón, fuera de la columna del cuello.
    trapezius = (
        (mesh.positions[:, 1] >= sh_y - 0.02)
        & (mesh.positions[:, 1] <= neck_y + 0.005)
        & (np.abs(mesh.positions[:, 0]) >= 0.70 * sh_x)
        & (np.abs(mesh.positions[:, 0]) <= sh_x)
    )
    # Solo vértices del tronco (descartando las mangas del brazo).
    w_chest = (mesh.weights * (mesh.joints == chest_j)).sum(axis=1)
    w_nh = (mesh.weights * ((mesh.joints == neck_j) | (mesh.joints == head_j))).sum(axis=1)
    trunk_trap = trapezius & ((w_chest + w_nh) > 0.5)
    assert int(trunk_trap.sum()) > 10
    assert float(w_nh[trunk_trap].max()) < 0.05


def test_spread_thigh_is_a_leg_and_not_an_arm(mesh: RiggedCharacterMesh) -> None:
    assert _main_bones(mesh, RIGHT_THIGH) <= {"rightUpperLeg", "rightLowerLeg"}


def test_bent_limbs_end_up_straight_in_t_pose(mesh: RiggedCharacterMesh) -> None:
    joints = mesh.joint_positions
    shoulder, hip = joints["rightUpperArm"], joints["rightUpperLeg"]

    elbow = mesh.positions[_vertices_at(mesh, POSE[RIGHT_ELBOW])].mean(axis=0)
    hand = mesh.positions[_vertices_at(mesh, POSE[RIGHT_WRIST])].mean(axis=0)
    assert hand[0] < elbow[0] < shoulder[0]
    assert abs(hand[1] - shoulder[1]) < 0.06

    ankle = mesh.positions[_vertices_at(mesh, POSE[RIGHT_ANKLE])].mean(axis=0)
    assert abs(ankle[0] - hip[0]) < 0.08


def test_waist_has_no_gap_between_torso_and_legs(mesh: RiggedCharacterMesh) -> None:
    hip_y = mesh.joint_positions["hips"][1]
    near = np.abs(mesh.positions[:, 0]) < 0.12
    band = near & (np.abs(mesh.positions[:, 1] - hip_y) < 0.20)
    heights = np.sort(mesh.positions[band, 1])
    assert np.diff(heights).max() < 0.03


def test_mesh_is_valid_and_stands_at_human_height(mesh: RiggedCharacterMesh) -> None:
    assert np.allclose(mesh.weights.sum(axis=1), 1.0, atol=1e-4)
    assert mesh.indices.max() < len(mesh.positions)
    assert np.isfinite(mesh.positions).all() and np.isfinite(mesh.normals).all()
    body = mesh.positions[_vertices_at(mesh, HEAD_TOP)][:, 1].max() - mesh.positions[:, 1].min()
    assert 1.45 < body < 1.80


def test_character_seen_from_behind_keeps_each_arm_on_its_side() -> None:
    swapped = {
        LEFT_SHOULDER: RIGHT_SHOULDER,
        LEFT_ELBOW: RIGHT_ELBOW,
        LEFT_WRIST: RIGHT_WRIST,
        LEFT_HIP: RIGHT_HIP,
        LEFT_KNEE: RIGHT_KNEE,
        LEFT_ANKLE: RIGHT_ANKLE,
    }
    swapped |= {b: a for a, b in swapped.items()}
    alpha = _silhouette()
    behind = _keypoints({swapped.get(i, i): p for i, p in POSE.items()})
    front = infer_character_layout(alpha, _keypoints())
    assert infer_character_layout(alpha, behind) == front


def test_unseen_legs_stay_with_the_torso_and_not_with_a_hanging_hand() -> None:
    legs = (LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)
    alpha = _silhouette()
    cv2.rectangle(alpha, (112, 240), (188, 399), 1.0, -1)  # Falda larga
    alpha[:, :100] = 0.0
    alpha[280:, 190:] = 0.0
    pose = _keypoints({i: p for i, p in POSE.items() if i not in legs})
    pose[LEFT_ELBOW, :2], pose[LEFT_WRIST, :2] = (205 / W, 190 / H), (200 / W, 260 / H)
    cv2.line(alpha, (205, 190), (200, 262), 1.0, 18)
    layout = infer_character_layout(alpha, pose)
    mesh = build_rigged_character_mesh(alpha, alpha * 0.5, layout, grid_height=120)
    assert _main_bones(mesh, (170, 340)) <= {"hips", "spine"}


def test_without_a_detected_body_nothing_is_torn_apart() -> None:
    alpha = _silhouette()
    layout = infer_character_layout(alpha, None)
    mesh = build_rigged_character_mesh(alpha, alpha * 0.5, layout, grid_height=120)
    moving = {CANONICAL_BONES[j] for j in np.unique(mesh.joints[mesh.weights > 0.0])}
    assert moving <= {"hips", "spine", "chest", "neck", "head"}


def test_open_palm_hand_is_pronated_to_standard_t_pose() -> None:
    """Una mano abierta con pulgar arriba (+Y) se prona +90° en X: palma abajo (-Y), pulgar en +Z."""
    from curituber.avatar.parts import L_ARM
    from curituber.avatar.skinning import hand_pronation_angle, pronate_arm

    rest = {"leftUpperArm": (0.18, 1.35, 0.0), "leftHand": (0.60, 1.35, 0.0)}
    # Antebrazo de 6cm de ancho en Y, palma abierta de 11cm con pulgar sobresaliendo arriba (+Y).
    xs_w, ys_w = np.meshgrid(np.linspace(0.54, 0.60, 5), np.linspace(1.32, 1.38, 5))
    xs_h, ys_h = np.meshgrid(np.linspace(0.61, 0.70, 8), np.linspace(1.31, 1.42, 8))
    xy = np.vstack(
        [
            np.column_stack([xs_w.ravel(), ys_w.ravel()]),
            np.column_stack([xs_h.ravel(), ys_h.ravel()]),
        ]
    )
    prog = np.concatenate([np.full(xs_w.size, 1.9), np.linspace(2.1, 2.5, xs_h.size)])
    reach = np.full(len(xy), 0.03)

    angle = hand_pronation_angle(L_ARM, xy, prog, reach, rest)
    assert angle == pytest.approx(np.pi * 0.5)

    # Al pronar, la cara frontal (+Z) pasa a mirar abajo (-Y) y el pulgar (+Y) pasa a mirar al frente (+Z).
    pos = np.column_stack([xy, np.full(len(xy), 0.02, dtype=np.float32)]).astype(np.float32)
    nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(xy), 1))
    p_rot, n_rot = pronate_arm(pos, nrm, prog, 1.35, angle)
    hand = prog > 2.0
    assert float(n_rot[hand, 1].mean()) == pytest.approx(-1.0, abs=1e-4)
    assert float(p_rot[hand, 2].max()) > 0.06  # Pulgar hacia +Z

    # Una mano abierta cuyos dedos caen algo hacia abajo (desviación cubital) también se prona.
    xs_u, ys_u = np.meshgrid(np.linspace(0.61, 0.70, 8), np.linspace(1.295, 1.412, 8))
    xy_ulnar = np.vstack(
        [
            np.column_stack([xs_w.ravel(), ys_w.ravel()]),
            np.column_stack([xs_u.ravel(), ys_u.ravel()]),
        ]
    )
    assert hand_pronation_angle(L_ARM, xy_ulnar, prog, reach, rest) == pytest.approx(np.pi * 0.5)

    # Una mano relajada de canto (dedos curvados hacia -Y) no se gira.
    xy_down = xy.copy()
    xy_down[hand, 1] = 1.35 - (xy_down[hand, 1] - 1.35)
    assert hand_pronation_angle(L_ARM, xy_down, prog, reach, rest) == 0.0


def test_open_hand_fingers_build_volumetric_3d_capsules() -> None:
    """Una mano abierta genera 5 cápsulas 3D con volumen real y 2 falanges por dedo."""
    from curituber.avatar.finger_capsules import build_finger_capsules
    from curituber.avatar.hand_rig import detect_hand_fingers
    from curituber.avatar.parts import L_ARM
    from curituber.avatar.rest_skeleton import fit_rest_skeleton

    # Silueta sintética de alta resolución con mano izquierda abierta y 5 dedos claros.
    img_h, img_w = 800, 500
    alpha = np.zeros((img_h, img_w), dtype=np.uint8)
    pts = {
        NOSE: (250, 120),
        LEFT_SHOULDER: (310, 200),
        RIGHT_SHOULDER: (190, 200),
        LEFT_ELBOW: (355, 310),
        LEFT_WRIST: (395, 410),
        RIGHT_ELBOW: (145, 310),
        RIGHT_WRIST: (105, 410),
        LEFT_HIP: (285, 420),
        RIGHT_HIP: (215, 420),
        LEFT_KNEE: (290, 590),
        RIGHT_KNEE: (210, 590),
        LEFT_ANKLE: (290, 750),
        RIGHT_ANKLE: (210, 750),
    }
    cv2.circle(alpha, pts[NOSE], 45, 1, -1)
    cv2.rectangle(alpha, (190, 195), (310, 425), 1, -1)
    for chain, px in (
        ((LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), 26),
        ((RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST), 26),
        ((LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), 38),
        ((RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE), 38),
    ):
        cv2.polylines(alpha, [np.array([pts[i] for i in chain], dtype=np.int32)], False, 1, px)
    # Palma y 5 dedos largos bien separados en la mano izquierda (alrededor de LEFT_WRIST).
    wx, wy = pts[LEFT_WRIST]
    dx, dy = wx - pts[LEFT_ELBOW][0], wy - pts[LEFT_ELBOW][1]
    flen = float(np.hypot(dx, dy))
    ux, uy = dx / flen, dy / flen
    px_u, py_u = uy, -ux  # +pulgar (hacia afuera/arriba)
    cv2.circle(alpha, (int(wx + 18 * ux), int(wy + 18 * uy)), 22, 1, -1)
    for deg, length in ((-30, 68), (-14, 78), (0, 84), (15, 78), (44, 56)):
        rad = np.radians(deg)
        tx = int(round(wx + length * (np.cos(rad) * ux + np.sin(rad) * px_u)))
        ty = int(round(wy + length * (np.cos(rad) * uy + np.sin(rad) * py_u)))
        cv2.line(alpha, (wx, wy), (tx, ty), 1, 9)

    pose = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    for idx, (x, y) in pts.items():
        pose[idx] = (x / img_w, y / img_h, 0.9)
    layout = infer_character_layout(alpha.astype(np.float32), pose)
    rest = fit_rest_skeleton(layout)

    specs = detect_hand_fingers(alpha.astype(np.float32), layout, L_ARM)
    assert specs is not None and len(specs) == 5
    fmesh = build_finger_capsules(L_ARM, layout, rest, specs, np.pi * 0.5)
    expected_bones = {
        f"left{name}{suf}"
        for name in ("Thumb", "Index", "Middle", "Ring", "Pinky")
        for suf in ("", "Tip")
    }
    assert set(fmesh.knuckles) == expected_bones
    # Volumen 3D real en Y (grosor palma-dorso > 12mm, nunca plano z=0).
    assert float(fmesh.positions[:, 1].max() - fmesh.positions[:, 1].min()) > 0.012
    assert (
        fmesh.knuckles["leftThumb"][2]
        > fmesh.knuckles["leftIndex"][2]
        > fmesh.knuckles["leftPinky"][2]
    )
    assert fmesh.knuckles["leftMiddleTip"][0] > fmesh.knuckles["leftMiddle"][0]
    # El pulgar tiene una ligera caída palmar (-Y) respecto al plano del índice para no quedar plano.
    assert fmesh.knuckles["leftThumbTip"][1] < fmesh.knuckles["leftIndexTip"][1]
    assert np.allclose(fmesh.weights.sum(axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(fmesh.normals, axis=1), 1.0, atol=1e-3)
    used_bones = {CANONICAL_BONES[j] for j in np.unique(fmesh.joints[fmesh.weights > 0.25])}
    assert expected_bones <= used_bones

    # Con cápsulas de dedos activas, la palma no debe llevar peso de `leftFingers` (evita doblez doble).
    from curituber.avatar.skinning import pose_limb

    palm_xy = np.array([layout.to_world_xy(pts[LEFT_WRIST][0] / img_w, pts[LEFT_WRIST][1] / img_h)])
    posed_caps = pose_limb(
        L_ARM, palm_xy, np.array([2.7]), np.array([0.04]), layout, rest, has_finger_capsules=True
    )
    lf_idx = CANONICAL_BONES.index("leftFingers")
    assert float((posed_caps.weights * (posed_caps.joints == lf_idx)).sum()) == 0.0

    # Todos los nudillos y raíces enterradas deben quedar dentro del ancho real de la palma (sin dedos flotando).
    for spec in specs:
        if spec.name != "Thumb":
            assert spec.radius_m <= 0.011
        else:
            assert spec.radius_m <= 0.0125
    by_name = {s.name: s for s in specs}
    assert (
        by_name["Pinky"].base_local[1]
        < by_name["Ring"].base_local[1]
        < by_name["Middle"].base_local[1]
        < by_name["Index"].base_local[1]
    )
    # En una mano en abanico, las bases de meñique e índice deben ser más estrechas que las puntas (ancladas en la palma).
    base_span = by_name["Index"].base_local[1] - by_name["Pinky"].base_local[1]
    tip_span = by_name["Index"].tip_local[1] - by_name["Pinky"].tip_local[1]
    assert base_span < tip_span

    # La raíz enterrada (anillo 0) de cada dedo debe cerrarse hacia dentro de la palma, nunca abierta,
    # y justo fuera de la palma el dedo es más gordo que a mitad de falange (nace sin escalón).
    rings = fmesh.positions.reshape(fmesh.ring_grid + (3,))
    spread = np.linalg.norm(rings - rings.mean(axis=2, keepdims=True), axis=3).max(axis=2)
    n_rings = fmesh.ring_grid[1]
    for fi in range(5):
        root = float(spread[fi, 1 : n_rings // 2].max())
        assert float(spread[fi, 0]) < 0.25 * root
        assert root > 1.15 * float(spread[fi, n_rings // 2])

    # `trim_palm` debe conservar entera la membrana entre índice y pulgar sin morder un hueco
    # y recortar limpiamente el pulgar 2D que sobra (la parte suelta, más allá de su nudillo).
    from curituber.avatar.palm_shape import trim_palm

    wx_r, wy_r, _ = rest["leftHand"]
    ix_b, th_m, th_t = (
        np.array(by_name["Index"].base_local),
        np.array(by_name["Thumb"].mid_local),
        np.array(by_name["Thumb"].tip_local),
    )
    web_pt = 0.5 * (ix_b + th_m) - (0.004, 0.0)
    loose_thumb_pt = 0.5 * (th_m + th_t)
    test_pts = np.array([web_pt, loose_thumb_pt]) + (wx_r, wy_r)
    dummy_mask = np.zeros((2, 2), dtype=bool)
    dummy_mask[0, 0] = True
    dummy_mask[0, 1] = True
    trimmed, _ = trim_palm(
        dummy_mask,
        test_pts,
        np.array([2.4, 2.4]),
        np.array([0.04, 0.04]),
        L_ARM,
        rest,
        specs,
        cell_m=0.008,
    )
    assert bool(trimmed[0, 0]) is True  # Membrana pulgar-índice intacta (sin hueco)
    assert bool(trimmed[0, 1]) is False  # Silueta 2D del pulgar recortada limpiamente


def test_chin_moves_with_the_head_and_the_neck_takes_the_turn() -> None:
    """La barbilla va rígida con la cabeza; el paso a cuello queda debajo, a lo largo del cuello.

    Antes la cabeza empezaba a pesar por debajo del mentón y no pesaba del todo hasta la boca: al
    girar o asentir, la barbilla tiraba del cuello y el cuello de la barbilla.
    """
    points = {**POSE, NOSE: (150, 70), LEFT_SHOULDER: (180, 140), RIGHT_SHOULDER: (120, 140)}
    points.update({LEFT_ELBOW: (225, 150), LEFT_WRIST: (265, 160)})
    points.update({RIGHT_ELBOW: (75, 150), RIGHT_WRIST: (35, 160)})
    canvas = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(canvas, (150, 70), 30, 1, -1)
    cv2.rectangle(canvas, (140, 95), (160, 136), 1, -1)  # Cuello
    cv2.rectangle(canvas, (182, 70), (190, 122), 1, -1)  # Mechón que cuelga junto a la cara
    cv2.rectangle(canvas, (118, 132), (182, 246), 1, -1)
    for chain in (
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    ):
        cv2.polylines(canvas, [np.array([points[i] for i in chain], np.int32)], False, 1, 16)
    alpha = canvas.astype(np.float32)
    layout = infer_character_layout(alpha, _keypoints(points))
    mesh = build_rigged_character_mesh(alpha, alpha * 0.5, layout, grid_height=120)
    head_j = CANONICAL_BONES.index("head")
    head_w = (mesh.weights * (mesh.joints == head_j)).sum(axis=1)

    def head_at(pixel: Pixel) -> np.ndarray:
        found = _vertices_at(mesh, pixel)
        assert len(found), f"no hay malla en {pixel}"
        return head_w[found]

    chin = round(layout.chin_y * H)
    assert head_at((150, 80)).min() > 0.99  # Cara
    assert head_at((150, chin - 2)).min() > 0.95  # Barbilla, entera con la cabeza
    neck = [float(head_at((150, y)).mean()) for y in range(chin + 2, 137, 3)]
    assert neck == sorted(neck, reverse=True) and neck[-1] < 0.05  # Baja poco a poco hasta la base
    assert any(0.1 < w < 0.9 for w in neck)  # La mezcla está en el cuello, no en la barbilla
    assert head_at((186, 110)).min() > 0.95  # El pelo junto a la cara sigue a la cabeza
