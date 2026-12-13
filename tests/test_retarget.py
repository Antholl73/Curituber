"""Pruebas unitarias para el motor de retargeting 3D."""

from __future__ import annotations

import math

import numpy as np
import pytest

from curituber.core.math3d import quat_identity, quat_mul, quat_rotate_vec
from curituber.core.topology import (
    BLENDSHAPE_KEYS,
    FACE_LANDMARK_COUNT,
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.core.types import CalibrationState, PostureMode, PostureState, TrackingFrame
from curituber.retarget.skeleton import resolve_bone_name
from curituber.retarget.solver import HumanoidRetargeter
from curituber.retarget.wrist_target import estimate_hands_together_weight


def _make_tracking_frame(
    *,
    pose_detected: bool = True,
    yaw_deg: float = 0.0,
    lower_blend: float = 0.0,
    raise_left_arm: bool = False,
    bend_left_knee: bool = False,
) -> TrackingFrame:
    world = np.zeros((33, 3), dtype=np.float32)
    vis = np.ones((33,), dtype=np.float32)
    # T-pose estándar en MediaPipe (+Y abajo)
    world[LEFT_SHOULDER] = [0.2, -0.4, 0.0]
    world[RIGHT_SHOULDER] = [-0.2, -0.4, 0.0]
    world[LEFT_ELBOW] = [0.45, -0.4, 0.0]
    world[LEFT_WRIST] = [0.7, -0.4, 0.0]
    world[RIGHT_HIP] = [-0.1, 0.0, 0.0]
    world[LEFT_HIP] = [0.1, 0.0, 0.0]
    world[LEFT_KNEE] = [0.1, 0.4, 0.0]
    world[LEFT_ANKLE] = [0.1, 0.8, 0.0]
    world[RIGHT_KNEE] = [-0.1, 0.4, 0.0]
    world[RIGHT_ANKLE] = [-0.1, 0.8, 0.0]

    if raise_left_arm:
        world[LEFT_ELBOW] = [0.2, -0.65, 0.0]
        world[LEFT_WRIST] = [0.2, -0.90, 0.0]

    if bend_left_knee:
        world[LEFT_KNEE] = [0.1, 0.35, -0.25]
        world[LEFT_ANKLE] = [0.1, 0.70, 0.05]

    return TrackingFrame(
        timestamp_s=1.0,
        pose_detected=pose_detected,
        face_detected=True,
        left_hand_detected=False,
        right_hand_detected=False,
        pose_world=world,
        pose_image=np.full((33, 2), 0.5, dtype=np.float32),
        pose_visibility=vis,
        left_hand_world=np.zeros((21, 3), dtype=np.float32),
        left_hand_image=np.zeros((21, 2), dtype=np.float32),
        right_hand_world=np.zeros((21, 3), dtype=np.float32),
        right_hand_image=np.zeros((21, 2), dtype=np.float32),
        left_hand_openness=0.5,
        right_hand_openness=0.5,
        face_image=np.zeros((FACE_LANDMARK_COUNT, 2), dtype=np.float32),
        face_blendshapes={k: 0.0 for k in BLENDSHAPE_KEYS},
        mic_mouth_open=0.3,
        mouth_open_effective=0.5,
        head_rotation_matrix=np.eye(3, dtype=np.float32),
        head_euler_deg=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        gaze_xy=(0.2, -0.1),
        posture=PostureState(
            mode=PostureMode.FULL_BODY if lower_blend > 0.5 else PostureMode.UPPER_BODY,
            lower_body_blend=lower_blend,
            body_yaw_deg=yaw_deg,
            hip_yaw_deg=yaw_deg,
            hip_roll_deg=0.0,
            torso_twist_deg=0.0,
            hip_sway=0.0,
            hip_center_xy=(0.5, 0.7),
            hips_visible=True,
            upper_confidence=0.95,
            lower_confidence=0.9 if lower_blend > 0.5 else 0.0,
        ),
    )


def test_bone_alias_resolution() -> None:
    assert resolve_bone_name("mixamorig:Hips") == "hips"
    assert resolve_bone_name("mixamorigLeftArm") == "leftUpperArm"
    assert resolve_bone_name("Right_Upper_Leg") == "rightUpperLeg"
    assert resolve_bone_name("unknown_prop") is None


def test_retargeter_arm_aim_and_360_yaw() -> None:
    retargeter = HumanoidRetargeter()
    tf = _make_tracking_frame(raise_left_arm=True, yaw_deg=0.0)
    pose = retargeter.solve(tf)

    # Brazo izquierdo (+X en reposo) debe apuntar hacia +Y al levantar el brazo
    arm_dir = quat_rotate_vec(
        pose.local_rotations["leftUpperArm"],
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert np.allclose(arm_dir, [0.0, 1.0, 0.0], atol=0.1)

    # Giro 180° en cadera debe voltear el eje frontal +Z hacia -Z
    tf_back = _make_tracking_frame(yaw_deg=180.0)
    pose_back = retargeter.solve(tf_back)
    front_dir = quat_rotate_vec(
        pose_back.local_rotations["hips"],
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    assert np.allclose(front_dir, [0.0, 0.0, -1.0], atol=0.05)


def test_retargeter_seated_vs_full_body_leg_blend() -> None:
    retargeter = HumanoidRetargeter()

    seated_pose = retargeter.solve(_make_tracking_frame(lower_blend=0.0, bend_left_knee=True))
    assert np.allclose(seated_pose.local_rotations["leftUpperLeg"], quat_identity(), atol=1e-4)

    standing_pose = retargeter.solve(_make_tracking_frame(lower_blend=1.0, bend_left_knee=True))
    assert not np.allclose(
        standing_pose.local_rotations["leftUpperLeg"], quat_identity(), atol=0.05
    )


def test_retargeter_calibration_zeros_yaw() -> None:
    retargeter = HumanoidRetargeter()
    cal = CalibrationState(yaw_offset_deg=45.0, hip_offset_x=0.5)
    pose = retargeter.solve(_make_tracking_frame(yaw_deg=45.0), calibration=cal)
    front = quat_rotate_vec(
        pose.local_rotations["hips"],
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    assert math.isclose(float(front[2]), 1.0, abs_tol=1e-3)


def test_head_mirror_yaw_and_no_double_rotation_with_torso() -> None:
    retargeter = HumanoidRetargeter()
    tf = _make_tracking_frame(yaw_deg=0.0)
    tf.head_euler_deg = np.array(
        [0.0, 30.0, 0.0], dtype=np.float32
    )  # Girar hacia +X (der. pantalla)
    pose = retargeter.solve(tf)

    head_total = quat_mul(pose.local_rotations["neck"], pose.local_rotations["head"])
    nose = quat_rotate_vec(head_total, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert nose[0] > 0.45  # Mira hacia +X (derecha de pantalla)
    # La cabeza absorbe la mayor parte del giro (~80%) para no retorcer la base del cuello/hombros.
    neck_deg = 2.0 * math.degrees(math.acos(min(1.0, abs(float(pose.local_rotations["neck"][3])))))
    head_deg = 2.0 * math.degrees(math.acos(min(1.0, abs(float(pose.local_rotations["head"][3])))))
    assert head_deg > neck_deg * 3.0

    # Si torso y cabeza giran +30° hacia +X juntos, el cuello local no debe duplicar el giro
    tf_both = _make_tracking_frame(yaw_deg=-30.0)  # -30 en posture.py = +30° en OpenGL (+X)
    tf_both.head_euler_deg = np.array([0.0, 30.0, 0.0], dtype=np.float32)
    pose_both = retargeter.solve(tf_both)
    local_neck_head = quat_mul(pose_both.local_rotations["neck"], pose_both.local_rotations["head"])
    assert np.allclose(local_neck_head, quat_identity(), atol=0.05)


def test_hand_palm_and_thumb_orientation_facing_camera() -> None:
    retargeter = HumanoidRetargeter()
    tf = _make_tracking_frame(raise_left_arm=True)

    # Mano en lado derecho (+X) con dedos arriba (-Y en MP) y palma hacia cámara (-Z en MP):
    # índice hacia centro (-X en imagen), meñique hacia borde (+X en imagen)
    lh = np.zeros((21, 3), dtype=np.float32)
    lh[0] = [0.0, 0.08, 0.0]
    lh[9] = [0.0, -0.02, 0.0]
    lh[5] = [-0.04, 0.0, 0.0]
    lh[17] = [0.04, 0.0, 0.0]
    tf.left_hand_detected = True
    tf.left_hand_world = lh

    pose = retargeter.solve(tf)
    # Acumular cadena hasta leftHand: chest -> leftUpperArm -> leftLowerArm -> leftHand
    q_chest = quat_mul(
        pose.local_rotations["hips"],
        quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
    )
    q_arm = quat_mul(
        q_chest,
        quat_mul(
            pose.local_rotations["leftUpperArm"],
            quat_mul(pose.local_rotations["leftLowerArm"], pose.local_rotations["leftHand"]),
        ),
    )

    palm_dir = quat_rotate_vec(q_arm, np.array([0.0, -1.0, 0.0], dtype=np.float32))
    thumb_dir = quat_rotate_vec(q_arm, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert np.allclose(palm_dir, [0.0, 0.0, 1.0], atol=0.1)  # Palma hacia cámara (+Z)
    assert np.allclose(thumb_dir, [-1.0, 0.0, 0.0], atol=0.1)  # Pulgar hacia adentro (-X)


def test_hand_axial_twist_splits_between_forearm_and_wrist() -> None:
    from curituber.core.math3d import quat_from_axis_angle
    from curituber.retarget.ik import split_axial_twist

    axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    q_flip = quat_from_axis_angle(axis, math.radians(160.0))
    q_fa, q_hand = split_axial_twist(q_flip, axis, fraction=0.5)
    # El producto conserva exactamente la orientación final, pero cada articulación gira la mitad.
    combined = quat_mul(q_fa, q_hand)
    assert abs(float(np.dot(combined, q_flip))) == pytest.approx(1.0, abs=1e-4)
    fa_deg = 2.0 * math.degrees(math.acos(min(1.0, abs(float(q_fa[3])))))
    hand_deg = 2.0 * math.degrees(math.acos(min(1.0, abs(float(q_hand[3])))))
    assert fa_deg == pytest.approx(80.0, abs=0.5)
    assert hand_deg == pytest.approx(80.0, abs=0.5)


def test_individual_finger_curls_drive_peace_sign_independently() -> None:
    retargeter = HumanoidRetargeter()
    tf = _make_tracking_frame(raise_left_arm=True)
    lh = np.zeros((21, 3), dtype=np.float32)
    lh[0] = [0.0, 0.0, 0.0]
    # Índice (5..8) y medio (9..12) completamente estirados hacia -Y (arriba en MP).
    for base_x, chain in ((-0.025, (5, 6, 7, 8)), (0.0, (9, 10, 11, 12))):
        for k, idx in enumerate(chain, start=1):
            lh[idx] = [base_x, -0.04 * k, 0.0]
    # Anular (13..16) y meñique (17..20) doblados hacia la palma (+Z en MP).
    for base_x, (mcp, pip, dip, tip) in ((0.02, (13, 14, 15, 16)), (0.04, (17, 18, 19, 20))):
        lh[mcp] = [base_x, -0.07, 0.0]
        lh[pip] = [base_x, -0.07, 0.035]
        lh[dip] = [base_x, -0.04, 0.035]
        lh[tip] = [base_x, -0.02, 0.015]
    # Pulgar (1..4) doblado cruzando hacia el meñique.
    lh[1], lh[2], lh[3], lh[4] = (
        [-0.03, -0.02, 0.0],
        [-0.04, -0.04, 0.01],
        [0.0, -0.05, 0.03],
        [0.03, -0.06, 0.02],
    )

    tf.left_hand_detected = True
    tf.left_hand_world = lh
    pose = retargeter.solve(tf)

    def rot_deg(name: str) -> float:
        q = pose.local_rotations[name]
        return 2.0 * math.degrees(math.acos(min(1.0, abs(float(q[3])))))

    assert rot_deg("leftIndex") < 18.0
    assert rot_deg("leftMiddle") < 18.0
    assert rot_deg("leftIndexTip") < 12.0
    assert rot_deg("leftMiddleTip") < 12.0
    assert rot_deg("leftRing") > 45.0
    assert rot_deg("leftRingTip") > 55.0
    assert rot_deg("leftPinky") > 45.0
    assert rot_deg("leftPinkyTip") > 55.0
    assert rot_deg("leftThumb") > 35.0
    assert rot_deg("leftThumbTip") > 30.0


def test_finger_splay_separates_v_sign_and_foreshortened_curl_closes_fist() -> None:
    from curituber.retarget.ik import estimate_finger_poses

    # Mano en V abierta: índice inclinado hacia pulgar (-X en MP) y medio hacia meñique (+X).
    hw = np.zeros((21, 3), dtype=np.float32)
    hw[0] = [0.0, 0.0, 0.0]
    hw[5], hw[9], hw[13], hw[17] = (
        [-0.03, -0.08, 0.0],
        [0.0, -0.085, 0.0],
        [0.025, -0.08, 0.0],
        [0.045, -0.075, 0.0],
    )
    # Índice hacia -X (splay positivo hacia pulgar) y medio hacia +X (splay negativo hacia meñique).
    for k, idx in enumerate((6, 7, 8), start=1):
        hw[idx] = [-0.03 - 0.015 * k, -0.08 - 0.025 * k, 0.0]
    for k, idx in enumerate((10, 11, 12), start=1):
        hw[idx] = [0.010 * k, -0.085 - 0.026 * k, 0.0]
    # Anular cerrado con poca profundidad Z (escorzo mirando a cámara: punta pegada a la palma).
    hw[14] = [0.025, -0.10, -0.01]
    hw[15] = [0.025, -0.08, -0.015]
    hw[16] = [0.025, -0.055, -0.005]
    hw[18], hw[19], hw[20] = [0.045, -0.095, -0.01], [0.045, -0.075, -0.01], [0.045, -0.055, 0.0]
    hw[1], hw[2], hw[3], hw[4] = (
        [-0.03, -0.03, 0.0],
        [-0.05, -0.05, 0.0],
        [-0.07, -0.07, 0.0],
        [-0.09, -0.09, 0.0],
    )

    poses = estimate_finger_poses(hw)
    assert poses["Index"][2] > poses["Middle"][2] + 10.0  # Apertura en V clara
    assert poses["Ring"][0] > 0.70 and poses["Ring"][1] > 0.70  # Cierre completo pese al escorzo Z


def test_closed_fist_curls_fanned_fingers_parallel_and_wraps_thumb() -> None:
    from curituber.retarget.skeleton import (
        CANONICAL_BONES,
        DEFAULT_REST_DIRS,
        extract_finger_rest_dirs,
    )

    # Simular un avatar cuya mano de referencia tenía los dedos muy abiertos en abanico.
    rest_t = np.zeros((len(CANONICAL_BONES), 3), dtype=np.float32)
    idx = {name: i for i, name in enumerate(CANONICAL_BONES)}
    rest_t[idx["leftIndexTip"]] = [math.cos(math.radians(24.0)), 0.0, math.sin(math.radians(24.0))]
    rest_t[idx["leftMiddleTip"]] = [1.0, 0.0, 0.0]
    rest_t[idx["leftRingTip"]] = [math.cos(math.radians(-12.0)), 0.0, math.sin(math.radians(-12.0))]
    rest_t[idx["leftPinkyTip"]] = [
        math.cos(math.radians(-26.0)),
        0.0,
        math.sin(math.radians(-26.0)),
    ]
    rest_t[idx["leftThumbTip"]] = [0.60, -0.05, 0.80]
    finger_dirs = extract_finger_rest_dirs(list(CANONICAL_BONES), rest_t)
    rt = HumanoidRetargeter(rest_dirs={**DEFAULT_REST_DIRS, **finger_dirs})

    # Puño cerrado mirando a cámara (puntas pegadas a la palma superior, poco Z).
    fist = np.zeros((21, 3), dtype=np.float32)
    fist[0] = [0.0, 0.0, 0.0]
    for bx, (m, p, d, t) in (
        (-0.030, (5, 6, 7, 8)),
        (0.000, (9, 10, 11, 12)),
        (0.025, (13, 14, 15, 16)),
        (0.045, (17, 18, 19, 20)),
    ):
        fist[m] = [bx, -0.085, 0.0]
        fist[p] = [bx, -0.095, -0.025]
        fist[d] = [bx, -0.075, -0.025]
        fist[t] = [bx, -0.060, -0.005]
    # Pulgar cruzando por delante de índice/medio hacia el meñique.
    fist[1], fist[2] = [-0.030, -0.025, 0.0], [-0.040, -0.055, -0.010]
    fist[3], fist[4] = [-0.010, -0.072, -0.035], [0.020, -0.075, -0.030]

    tf = _make_tracking_frame(raise_left_arm=True)
    tf.left_hand_detected = True
    tf.left_hand_world = fist
    tf.left_hand_openness = 0.0
    pose = rt.solve(tf)

    # Al cerrar el puño, índice y meñique deben doblarse hacia atrás (-X) y converger paralelos en Z.
    for fname in ("Index", "Middle", "Ring", "Pinky"):
        v0 = finger_dirs[f"left{fname}"]
        q_mcp = pose.local_rotations[f"left{fname}"]
        q_tot = quat_mul(q_mcp, pose.local_rotations[f"left{fname}Tip"])
        prox_dir = quat_rotate_vec(q_mcp, v0)
        tip_dir = quat_rotate_vec(q_tot, v0)
        assert float(prox_dir[1]) < -0.85  # Falange proximal apunta hacia abajo (-Y)
        assert float(tip_dir[0]) < -0.60  # Punta se recoge hacia atrás dentro del puño (-X)
        assert abs(float(tip_dir[2])) < 0.15  # Convergencia: sin abrirse lateralmente

    # Pulgar desciende (-Y) y cruza desde +Z hacia los dedos cerrados.
    t0 = finger_dirs["leftThumb"]
    q_t = quat_mul(pose.local_rotations["leftThumb"], pose.local_rotations["leftThumbTip"])
    t_dir = quat_rotate_vec(q_t, t0)
    assert float(t_dir[1]) < -0.30
    assert float(t_dir[2]) < 0.25  # Ya no apunta recto hacia fuera en +Z (0.80 -> <0.25)

    # Mano abierta relajada: el pulgar NO debe meterse hacia dentro en reposo.
    open_h = np.zeros((21, 3), dtype=np.float32)
    open_h[0] = [0.0, 0.0, 0.0]
    for bx, chain in (
        (-0.03, (5, 6, 7, 8)),
        (0.0, (9, 10, 11, 12)),
        (0.025, (13, 14, 15, 16)),
        (0.045, (17, 18, 19, 20)),
    ):
        for k, i in enumerate(chain, start=1):
            open_h[i] = [bx, -0.04 * k, 0.0]
    open_h[1], open_h[2], open_h[3], open_h[4] = (
        [-0.03, -0.025, 0.0],
        [-0.05, -0.05, 0.0],
        [-0.062, -0.075, 0.0],
        [-0.072, -0.098, 0.0],
    )
    tf_open = _make_tracking_frame(raise_left_arm=True)
    tf_open.left_hand_detected = True
    tf_open.left_hand_world = open_h
    tf_open.left_hand_openness = 1.0
    pose_open = HumanoidRetargeter(rest_dirs={**DEFAULT_REST_DIRS, **finger_dirs}).solve(tf_open)
    q_to = pose_open.local_rotations["leftThumb"]
    thumb_rest_deg = 2.0 * math.degrees(math.acos(min(1.0, abs(float(q_to[3])))))
    assert thumb_rest_deg < 12.0


def test_clavicle_elevation_lifts_shoulders() -> None:
    retargeter = HumanoidRetargeter()
    tf = _make_tracking_frame()
    tf.posture.left_shoulder_elev_deg = 20.0
    tf.posture.right_shoulder_elev_deg = -8.0

    pose = retargeter.solve(tf)
    l_clav_dir = quat_rotate_vec(
        pose.local_rotations["leftShoulder"],
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    r_clav_dir = quat_rotate_vec(
        pose.local_rotations["rightShoulder"],
        np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert l_clav_dir[1] > 0.30  # Clavícula izquierda sube hacia +Y
    assert r_clav_dir[1] < -0.10  # Clavícula derecha baja hacia -Y


def test_arm_occlusion_hold_and_hand_rescue() -> None:
    retargeter = HumanoidRetargeter()
    tf1 = _make_tracking_frame(raise_left_arm=True)
    tf1.timestamp_s = 1.0
    pose1 = retargeter.solve(tf1)
    raised_dir = quat_rotate_vec(
        pose1.local_rotations["leftUpperArm"],
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert raised_dir[1] > 0.8

    # Se pierde la visibilidad del codo/muñeca durante 0.2s: el brazo sostiene la postura
    tf2 = _make_tracking_frame(raise_left_arm=True)
    tf2.timestamp_s = 1.2
    tf2.pose_visibility[LEFT_ELBOW] = 0.0
    tf2.pose_visibility[LEFT_WRIST] = 0.0
    pose2 = retargeter.solve(tf2)
    held_dir = quat_rotate_vec(
        pose2.local_rotations["leftUpperArm"],
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert held_dir[1] > 0.8

    # Codo visible, muñeca tapada por la cara, pero HandLandmarker ve la mano arriba del codo
    retargeter2 = HumanoidRetargeter()
    tf3 = _make_tracking_frame()
    tf3.pose_image[LEFT_SHOULDER] = [0.60, 0.50]
    tf3.pose_image[RIGHT_SHOULDER] = [0.40, 0.50]
    tf3.pose_image[LEFT_ELBOW] = [0.62, 0.60]
    tf3.pose_visibility[LEFT_WRIST] = 0.0
    tf3.left_hand_detected = True
    tf3.left_hand_image[0] = [0.54, 0.38]  # Mano arriba hacia la boca/cabeza
    pose3 = retargeter2.solve(tf3)

    q_forearm = quat_mul(
        pose3.local_rotations["leftUpperArm"],
        pose3.local_rotations["leftLowerArm"],
    )
    forearm_dir = quat_rotate_vec(q_forearm, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert forearm_dir[1] > 0.45  # Antebrazo apunta arriba hacia la mano rescatada


def test_head_keepout_prevents_wrist_clipping_inside_head() -> None:
    retargeter = HumanoidRetargeter()
    tf = _make_tracking_frame()
    # Codo hacia adelante y muñeca apuntando directo al centro de la cabeza (0, 1.59, 0)
    tf.pose_world[LEFT_ELBOW] = [0.22, -0.45, -0.22]
    tf.pose_world[LEFT_WRIST] = [0.02, -0.65, -0.02]
    pose = retargeter.solve(tf)

    q_chest = quat_mul(
        pose.local_rotations["hips"],
        quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
    )
    q_clav = quat_mul(q_chest, pose.local_rotations["leftShoulder"])
    q_upper = quat_mul(q_clav, pose.local_rotations["leftUpperArm"])
    q_lower = quat_mul(q_upper, pose.local_rotations["leftLowerArm"])

    u_dir = quat_rotate_vec(q_upper, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    l_dir = quat_rotate_vec(q_lower, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    shoulder_pos = np.array([0.18, 1.36, 0.0], dtype=np.float32)
    wrist_pos = shoulder_pos + u_dir * 0.26 + l_dir * 0.24
    head_center = np.array([0.0, 1.59, 0.0], dtype=np.float32)
    dist = float(np.linalg.norm(wrist_pos - head_center))
    assert dist >= 0.12  # Empujada fuera de la esfera de la cabeza, hacia adelante +Z
    assert wrist_pos[2] > 0.05


def test_hand_covering_mouth_reaches_avatar_mouth_height() -> None:
    retargeter = HumanoidRetargeter()
    tf = _make_tracking_frame()
    # Codo caído cerca de costillas en Pose (donde antes el antebrazo quedaba corto abajo de la cara)
    tf.pose_world[LEFT_ELBOW] = [0.22, -0.18, -0.15]
    tf.pose_world[LEFT_WRIST] = [0.05, -0.45, -0.25]
    tf.pose_image[LEFT_SHOULDER] = [0.65, 0.55]
    tf.pose_image[RIGHT_SHOULDER] = [0.35, 0.55]
    tf.face_image[[61, 291, 0, 17]] = [0.50, 0.35]

    tf.hand_over_face = True
    tf.hand_over_mouth = True
    tf.left_hand_detected = True
    tf.left_hand_image[0] = [0.50, 0.43]
    tf.left_hand_image[9] = [0.50, 0.35]  # Centro de palma exactamente sobre la boca en 2D
    tf.left_hand_world[0] = [0.0, 0.08, 0.0]
    tf.left_hand_world[9] = [0.0, -0.02, 0.0]
    tf.left_hand_world[5] = [-0.04, 0.0, 0.0]
    tf.left_hand_world[17] = [0.04, 0.0, 0.0]

    pose = retargeter.solve(tf)
    q_chest = quat_mul(
        pose.local_rotations["hips"],
        quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
    )
    q_clav = quat_mul(q_chest, pose.local_rotations["leftShoulder"])
    q_upper = quat_mul(q_clav, pose.local_rotations["leftUpperArm"])
    q_lower = quat_mul(q_upper, pose.local_rotations["leftLowerArm"])
    q_hand = quat_mul(q_lower, pose.local_rotations["leftHand"])

    u_dir = quat_rotate_vec(q_upper, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    l_dir = quat_rotate_vec(q_lower, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    palm_fwd = quat_rotate_vec(q_hand, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    wrist_pos = np.array([0.18, 1.36, 0.0], dtype=np.float32) + u_dir * 0.26 + l_dir * 0.24
    palm_center = wrist_pos + palm_fwd * 0.075
    assert abs(float(palm_center[0])) < 0.06
    assert 1.47 <= float(palm_center[1]) <= 1.58  # Altura exacta de la boca del maniquí (1.525)
    assert float(palm_center[2]) >= 0.11  # Delante de la boca, sin atravesar la cabeza


def test_hand_on_head_rests_at_crown_without_overshoot() -> None:
    def _solve_left_wrist(tf: TrackingFrame) -> np.ndarray:
        pose = HumanoidRetargeter().solve(tf)
        q_chest = quat_mul(
            pose.local_rotations["hips"],
            quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
        )
        q_clav = quat_mul(q_chest, pose.local_rotations["leftShoulder"])
        q_upper = quat_mul(q_clav, pose.local_rotations["leftUpperArm"])
        q_lower = quat_mul(q_upper, pose.local_rotations["leftLowerArm"])
        u_dir = quat_rotate_vec(q_upper, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        l_dir = quat_rotate_vec(q_lower, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        return np.array([0.18, 1.36, 0.0], dtype=np.float32) + u_dir * 0.26 + l_dir * 0.24

    # 1) Encuadre picado/cerca: distancia hombros->boca comprimida (0.16), boca->frente normal (0.18)
    tf_crown = _make_tracking_frame()
    tf_crown.pose_world[LEFT_ELBOW] = [0.35, -0.58, -0.15]
    tf_crown.pose_world[LEFT_WRIST] = [0.12, -0.82, -0.05]
    tf_crown.pose_image[LEFT_SHOULDER] = [0.68, 0.68]
    tf_crown.pose_image[RIGHT_SHOULDER] = [0.32, 0.68]
    tf_crown.pose_image[LEFT_WRIST] = [0.58, 0.26]
    tf_crown.face_image[[61, 291, 0, 17]] = [0.50, 0.52]
    tf_crown.face_image[10] = [0.50, 0.34]  # Frente (lm 10)
    tf_crown.left_hand_detected = True
    tf_crown.left_hand_image[0] = [0.60, 0.26]
    tf_crown.left_hand_image[9] = [0.52, 0.24]  # Palma apoyada sobre coronilla
    tf_crown.left_hand_world[0] = [0.06, 0.0, 0.0]
    tf_crown.left_hand_world[9] = [-0.02, -0.02, 0.0]

    wrist_crown = _solve_left_wrist(tf_crown)
    assert 1.65 <= float(wrist_crown[1]) <= 1.74  # Sobre el tope 1.705, no disparado hasta arriba
    assert float(wrist_crown[2]) <= 0.11  # Encima del cráneo, no flotando lejos al frente

    # 2) Misma pose sobre coronilla pero sin detección de HandLandmarker (respaldo 2D por Pose)
    tf_pose_only = _make_tracking_frame()
    tf_pose_only.pose_world = tf_crown.pose_world.copy()
    tf_pose_only.pose_image = tf_crown.pose_image.copy()
    tf_pose_only.pose_image[LEFT_WRIST] = [0.52, 0.25]
    tf_pose_only.face_image = tf_crown.face_image.copy()
    wrist_pose_only = _solve_left_wrist(tf_pose_only)
    assert 1.65 <= float(wrist_pose_only[1]) <= 1.74

    # 3) Brazo genuinamente levantado muy alto en el aire sí debe subir por encima de la cabeza
    tf_air = _make_tracking_frame()
    tf_air.pose_world = tf_crown.pose_world.copy()
    tf_air.pose_image = tf_crown.pose_image.copy()
    tf_air.face_image = tf_crown.face_image.copy()
    tf_air.left_hand_detected = True
    tf_air.left_hand_image[0] = [0.58, 0.12]
    tf_air.left_hand_image[9] = [0.52, 0.05]
    tf_air.left_hand_world[0] = [0.06, 0.0, 0.0]
    tf_air.left_hand_world[9] = [-0.02, -0.02, 0.0]
    wrist_air = _solve_left_wrist(tf_air)
    assert float(wrist_air[1]) >= 1.78


def test_hand_depth_moves_forward_and_back_with_apparent_scale() -> None:
    def _solve_wrist(rt: HumanoidRetargeter, tf: TrackingFrame) -> np.ndarray:
        pose = rt.solve(tf)
        q_chest = quat_mul(
            pose.local_rotations["hips"],
            quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
        )
        q_clav = quat_mul(q_chest, pose.local_rotations["leftShoulder"])
        q_upper = quat_mul(q_clav, pose.local_rotations["leftUpperArm"])
        q_lower = quat_mul(q_upper, pose.local_rotations["leftLowerArm"])
        u_dir = quat_rotate_vec(q_upper, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        l_dir = quat_rotate_vec(q_lower, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        return np.array([0.18, 1.36, 0.0], dtype=np.float32) + u_dir * 0.26 + l_dir * 0.24

    def _make_palm_frame(
        ts: float,
        scale_factor: float,
        *,
        cx: float = 0.72,
        cy: float = 0.45,
    ) -> TrackingFrame:
        tf = _make_tracking_frame()
        tf.timestamp_s = ts
        tf.image_aspect = 4.0 / 3.0
        # Pose world intencionalmente congelado cerca del cuerpo (simula Pose Z plano)
        tf.pose_world[LEFT_ELBOW] = [0.22, -0.28, -0.05]
        tf.pose_world[LEFT_WRIST] = [0.20, -0.35, -0.10]
        tf.pose_image[LEFT_SHOULDER] = [0.68, 0.55]
        tf.pose_image[RIGHT_SHOULDER] = [0.32, 0.55]
        tf.pose_image[LEFT_WRIST] = [cx, cy + 0.08]
        tf.face_image[[61, 291, 0, 17]] = [0.50, 0.35]
        tf.face_image[10] = [0.50, 0.17]

        tf.left_hand_detected = True
        # Palma métrica 3D fija (~10 cm de alto x 8 cm de ancho)
        tf.left_hand_world[0] = [0.0, 0.08, 0.0]
        tf.left_hand_world[9] = [0.0, -0.02, 0.0]
        tf.left_hand_world[5] = [-0.04, 0.0, 0.0]
        tf.left_hand_world[17] = [0.04, 0.0, 0.0]

        # En 2D con escala aparente proporcional a cercanía a la cámara (aspect=4/3)
        aspect = tf.image_aspect
        tf.left_hand_image[0] = [cx, cy + 0.10 * scale_factor * aspect]
        tf.left_hand_image[9] = [cx, cy]
        tf.left_hand_image[5] = [cx - 0.04 * scale_factor, cy + 0.02 * scale_factor * aspect]
        tf.left_hand_image[17] = [cx + 0.04 * scale_factor, cy + 0.02 * scale_factor * aspect]
        return tf

    rt_near = HumanoidRetargeter()
    wrist_mid = _solve_wrist(rt_near, _make_palm_frame(1.0, scale_factor=1.0))

    # Acercamos la mano 2.4x en imagen (p. ej. al lente de la webcam) manteniendo Pose Z congelado
    wrist_close = wrist_mid
    for step in range(1, 16):
        wrist_close = _solve_wrist(rt_near, _make_palm_frame(1.0 + step * 0.033, scale_factor=2.4))
    assert float(wrist_close[2]) >= 0.36
    assert float(wrist_close[2]) - float(wrist_mid[2]) >= 0.22

    # Alejamos la mano ligeramente detrás del plano de hombros (0.85x): debe retroceder en Z
    wrist_far = wrist_close
    for step in range(16, 36):
        wrist_far = _solve_wrist(rt_near, _make_palm_frame(1.0 + step * 0.033, scale_factor=0.85))
    assert float(wrist_far[2]) <= 0.10
    assert float(wrist_close[2]) - float(wrist_far[2]) >= 0.28

    # También debe extenderse hacia la cámara cuando la acercas a la altura del pecho (debajo de hombros)
    rt_chest = HumanoidRetargeter()
    wrist_chest_close = _solve_wrist(
        rt_chest, _make_palm_frame(1.0, scale_factor=2.3, cx=0.72, cy=0.61)
    )
    assert float(wrist_chest_close[2]) >= 0.34


def test_hands_behind_head_go_to_nape() -> None:
    def _solve_wrists(tf: TrackingFrame) -> tuple[np.ndarray, np.ndarray]:
        pose = HumanoidRetargeter().solve(tf)
        q_chest = quat_mul(
            pose.local_rotations["hips"],
            quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
        )
        res = []
        for sign, side in ((1.0, "left"), (-1.0, "right")):
            q_clav = quat_mul(q_chest, pose.local_rotations[f"{side}Shoulder"])
            q_upper = quat_mul(q_clav, pose.local_rotations[f"{side}UpperArm"])
            q_lower = quat_mul(q_upper, pose.local_rotations[f"{side}LowerArm"])
            rest = np.array([sign, 0.0, 0.0], dtype=np.float32)
            u_dir = quat_rotate_vec(q_upper, rest)
            l_dir = quat_rotate_vec(q_lower, rest)
            res.append(
                np.array([sign * 0.18, 1.36, 0.0], dtype=np.float32) + u_dir * 0.26 + l_dir * 0.24
            )
        return res[0], res[1]

    # 1) Pose estima muñeca en la zona cabeza/cuello, pero HandLandmarker no ve manos y los codos están abiertos:
    # debe colocar las manos detrás de la cabeza (en la nuca, Z negativo) y no al frente de la cara.
    tf_nape = _make_tracking_frame()
    tf_nape.pose_world[LEFT_ELBOW] = [0.40, -0.45, 0.05]
    tf_nape.pose_world[LEFT_WRIST] = [0.06, -0.60, 0.02]
    tf_nape.pose_world[RIGHT_ELBOW] = [-0.40, -0.45, 0.05]
    tf_nape.pose_world[RIGHT_WRIST] = [-0.06, -0.60, 0.02]
    tf_nape.pose_image[LEFT_SHOULDER] = [0.68, 0.65]
    tf_nape.pose_image[RIGHT_SHOULDER] = [0.32, 0.65]
    tf_nape.pose_image[LEFT_ELBOW] = [0.78, 0.56]
    tf_nape.pose_image[RIGHT_ELBOW] = [0.22, 0.56]
    tf_nape.pose_image[LEFT_WRIST] = [0.54, 0.42]
    tf_nape.pose_image[RIGHT_WRIST] = [0.46, 0.42]
    tf_nape.face_image[[61, 291, 0, 17]] = [0.50, 0.46]
    tf_nape.face_image[10] = [0.50, 0.28]

    wl, wr = _solve_wrists(tf_nape)
    assert float(wl[2]) <= -0.10
    assert float(wr[2]) <= -0.10
    assert 1.46 <= float(wl[1]) <= 1.68
    assert float(wl[0]) >= 0.04 and float(wr[0]) <= -0.04

    # 2) Incluso si Pose también pierde visibilidad de muñecas detrás de la nuca, los codos elevados
    # deben plegar ambos antebrazos detrás de la cabeza y nunca hacia el frente.
    tf_occ = _make_tracking_frame()
    tf_occ.pose_world = tf_nape.pose_world.copy()
    tf_occ.pose_image = tf_nape.pose_image.copy()
    tf_occ.pose_visibility[LEFT_WRIST] = 0.0
    tf_occ.pose_visibility[RIGHT_WRIST] = 0.0
    tf_occ.face_image = tf_nape.face_image.copy()

    wl_occ, wr_occ = _solve_wrists(tf_occ)
    assert float(wl_occ[2]) <= -0.10
    assert float(wr_occ[2]) <= -0.10
    assert 1.46 <= float(wl_occ[1]) <= 1.68
    assert float(wl_occ[0]) >= 0.04 and float(wr_occ[0]) <= -0.04


def test_crossed_chest_arms_engage_ik_without_nape_or_elbow_flip() -> None:
    def _solve_arms(tf: TrackingFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pose = HumanoidRetargeter().solve(tf)
        q_chest = quat_mul(
            pose.local_rotations["hips"],
            quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
        )
        wrists, uppers = [], []
        for sign, side in ((1.0, "left"), (-1.0, "right")):
            q_clav = quat_mul(q_chest, pose.local_rotations[f"{side}Shoulder"])
            q_upper = quat_mul(q_clav, pose.local_rotations[f"{side}UpperArm"])
            q_lower = quat_mul(q_upper, pose.local_rotations[f"{side}LowerArm"])
            rest = np.array([sign, 0.0, 0.0], dtype=np.float32)
            u_dir = quat_rotate_vec(q_upper, rest)
            l_dir = quat_rotate_vec(q_lower, rest)
            uppers.append(u_dir)
            wrists.append(
                np.array([sign * 0.18, 1.36, 0.0], dtype=np.float32) + u_dir * 0.26 + l_dir * 0.24
            )
        return wrists[0], wrists[1], uppers[0], uppers[1]

    # Brazo izquierdo cruzado al pecho bajo (-X), brazo derecho cruzado alto al frente (+X) sin HandLandmarker,
    # con pose_world ruidoso (codos doblados hacia atrás +Z en MP = -Z en GL).
    tf = _make_tracking_frame()
    tf.pose_image[LEFT_SHOULDER] = [0.68, 0.55]
    tf.pose_image[RIGHT_SHOULDER] = [0.32, 0.55]
    tf.pose_image[LEFT_ELBOW] = [0.74, 0.72]
    tf.pose_image[RIGHT_ELBOW] = [0.24, 0.62]  # rel_el_y = -0.194 (codo abierto pecho alto)
    tf.pose_image[LEFT_WRIST] = [0.40, 0.62]  # debajo de hombros pero cruzado
    tf.pose_image[RIGHT_WRIST] = [
        0.58,
        0.43,
    ]  # cruzado al frente del pecho/cuello, sin mano detectada

    # Pose world ruidoso intentando mandar los codos atrás y muñecas del lado errado
    tf.pose_world[LEFT_ELBOW] = [0.25, 0.0, 0.30]
    tf.pose_world[LEFT_WRIST] = [0.22, -0.05, 0.20]
    tf.pose_world[RIGHT_ELBOW] = [-0.25, 0.0, 0.30]
    tf.pose_world[RIGHT_WRIST] = [-0.18, -0.20, 0.20]

    tf.left_hand_detected = True
    tf.left_hand_image[0] = [0.40, 0.62]
    tf.left_hand_image[9] = [0.37, 0.58]  # Palma izquierda cruzada hacia el costado derecho
    tf.left_hand_world[0] = [0.05, 0.05, 0.0]
    tf.left_hand_world[9] = [-0.03, -0.03, 0.0]

    wl, wr, ul, ur = _solve_arms(tf)
    assert float(wl[0]) <= -0.02  # Izquierdo cruza al frente hacia -X pese a estar bajo hombros
    assert float(wl[2]) >= 0.10
    assert float(wr[0]) >= 0.02  # Derecho cruza al frente hacia +X
    assert float(wr[2]) >= 0.10  # No se dispara hacia la nuca (-Z) al cruzar alto
    assert float(ul[2]) >= -0.25 and float(ur[2]) >= -0.25  # Codos no invierten hacia atrás


def test_sudden_jump_smooth_transition_in_retargeter() -> None:
    # Un salto instantáneo de pose (brazo abajo -> brazo levantado arriba) debe suavizarse
    # progresivamente en varios frames en vez de teletransportarse de golpe en 1 frame.
    def _quat_angle(a: np.ndarray, b: np.ndarray) -> float:
        dot = min(1.0, abs(float(np.dot(a, b))))
        return 2.0 * math.acos(dot)

    rt = HumanoidRetargeter()
    tf_down = _make_tracking_frame(raise_left_arm=False)
    tf_down.pose_world[LEFT_ELBOW] = [0.22, 0.0, 0.0]
    tf_down.pose_world[LEFT_WRIST] = [0.22, 0.35, 0.0]
    tf_down.timestamp_s = 1.000
    pose0 = rt.solve(tf_down)

    tf_up = _make_tracking_frame(raise_left_arm=True)
    tf_up.timestamp_s = 1.033
    pose1 = rt.solve(tf_up)

    # Salto bruto ~180° en 33ms: el suavizador limita el paso angular en vez de teletransportar.
    step_angle = _quat_angle(
        pose0.local_rotations["leftUpperArm"], pose1.local_rotations["leftUpperArm"]
    )
    assert 0.25 <= step_angle <= 0.65

    # En frames siguientes converge suavemente hacia el brazo levantado (+Y)
    rest_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    pose_final = pose1
    for step in range(2, 16):
        tf_step = _make_tracking_frame(raise_left_arm=True)
        tf_step.timestamp_s = 1.000 + step * 0.033
        pose_final = rt.solve(tf_step)
    dir_final = quat_rotate_vec(pose_final.local_rotations["leftUpperArm"], rest_x)
    assert float(dir_final[1]) >= 0.90

    # Al perder pose_detected en el siguiente frame, no debe golpear en 1 frame hasta idle completo.
    tf_lost = _make_tracking_frame(pose_detected=False)
    tf_lost.timestamp_s = 1.000 + 16 * 0.033
    pose_lost = rt.solve(tf_lost)
    dir_lost = quat_rotate_vec(pose_lost.local_rotations["leftUpperArm"], rest_x)
    assert float(dir_lost[1]) > 0.25


def test_praying_and_clapping_hands_meet_symmetrically_in_front() -> None:
    tf = _make_tracking_frame()
    tf.image_aspect = 4.0 / 3.0
    tf.pose_image[LEFT_SHOULDER] = [0.68, 0.55]
    tf.pose_image[RIGHT_SHOULDER] = [0.32, 0.55]
    tf.pose_image[LEFT_ELBOW] = [0.70, 0.75]
    tf.pose_image[RIGHT_ELBOW] = [0.30, 0.75]
    tf.pose_image[LEFT_WRIST] = [0.51, 0.62]
    tf.pose_image[RIGHT_WRIST] = [0.49, 0.62]

    # Pose world ruidoso con profundidades distintas para izquierda y derecha
    tf.pose_world[LEFT_ELBOW] = [0.22, 0.05, -0.05]
    tf.pose_world[RIGHT_ELBOW] = [-0.22, 0.05, -0.05]
    tf.pose_world[LEFT_WRIST] = [0.06, -0.05, -0.10]
    tf.pose_world[RIGHT_WRIST] = [-0.08, -0.05, -0.25]

    # Ambas manos juntas en el centro del pecho, palmas verticales hacia adentro (pulgares al cuerpo)
    hand_w = np.zeros((21, 3), dtype=np.float32)
    hand_w[0] = [0.0, 0.08, 0.0]
    hand_w[9] = [0.0, -0.02, 0.0]
    hand_w[5] = [0.0, 0.0, 0.04]
    hand_w[17] = [0.0, 0.0, -0.04]

    tf.left_hand_detected = True
    tf.right_hand_detected = True
    tf.left_hand_world = hand_w.copy()
    tf.right_hand_world = hand_w.copy()
    tf.left_hand_openness = 0.85
    tf.right_hand_openness = 0.30
    tf.left_hand_image[0] = [0.505, 0.62]
    tf.left_hand_image[9] = [0.505, 0.56]
    tf.right_hand_image[0] = [0.495, 0.62]
    tf.right_hand_image[9] = [0.495, 0.56]

    pose = HumanoidRetargeter().solve(tf)
    q_chest = quat_mul(
        pose.local_rotations["hips"],
        quat_mul(pose.local_rotations["spine"], pose.local_rotations["chest"]),
    )
    wrists = {}
    palms = {}
    for sign, side in ((1.0, "left"), (-1.0, "right")):
        q_clav = quat_mul(q_chest, pose.local_rotations[f"{side}Shoulder"])
        q_upper = quat_mul(q_clav, pose.local_rotations[f"{side}UpperArm"])
        q_lower = quat_mul(q_upper, pose.local_rotations[f"{side}LowerArm"])
        q_hand = quat_mul(q_lower, pose.local_rotations[f"{side}Hand"])
        rest = np.array([sign, 0.0, 0.0], dtype=np.float32)
        u_dir = quat_rotate_vec(q_upper, rest)
        l_dir = quat_rotate_vec(q_lower, rest)
        wrists[side] = (
            np.array([sign * 0.18, 1.36, 0.0], dtype=np.float32) + u_dir * 0.26 + l_dir * 0.24
        )
        palms[side] = quat_rotate_vec(q_hand, np.array([0.0, -1.0, 0.0], dtype=np.float32))

    wl, wr = wrists["left"], wrists["right"]
    assert 0.015 <= float(wl[0]) <= 0.055
    assert -0.055 <= float(wr[0]) <= -0.015
    assert float(wl[2]) >= 0.16 and float(wr[2]) >= 0.16
    assert abs(float(wl[2]) - float(wr[2])) <= 0.03
    assert abs(float(wl[1]) - float(wr[1])) <= 0.03
    # Palma izquierda mira hacia -X (mano derecha) y palma derecha hacia +X (mano izquierda)
    assert float(palms["left"][0]) <= -0.75
    assert float(palms["right"][0]) >= 0.75


@pytest.mark.parametrize(
    ("left_x", "right_x", "expected"),
    [
        (0.53, 0.47, 1.0),  # Palmas en contacto, agrandadas por estar más cerca de la cámara
        (0.60, 0.40, 0.0),  # Separadas
        (0.46, 0.54, 0.0),  # Cruzadas: juntarlas descruzaría los brazos
    ],
)
def test_hands_together_weight_needs_contact_without_crossing(
    left_x: float, right_x: float, expected: float
) -> None:
    tf = _make_tracking_frame()
    tf.image_aspect = 4.0 / 3.0
    tf.pose_image[LEFT_SHOULDER] = [0.64, 0.45]
    tf.pose_image[RIGHT_SHOULDER] = [0.36, 0.45]
    tf.left_hand_detected = tf.right_hand_detected = True
    tf.left_hand_image[[0, 9]] = [[left_x, 0.70], [left_x, 0.60]]
    tf.right_hand_image[[0, 9]] = [[right_x, 0.70], [right_x, 0.60]]
    assert estimate_hands_together_weight(tf, 0.35) == pytest.approx(expected, abs=0.05)
