"""Pruebas de manos, expresiones faciales y pipeline integrado de tracking."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from curituber.assets.models import MODEL_SPECS, get_models_dir
from curituber.capture.camera import CameraConfig, WebcamCapture, _decode_bgr_rgb
from curituber.core.topology import (
    BLENDSHAPE_KEYS,
    FACE_LANDMARK_COUNT,
    LEFT_ELBOW,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_WRIST,
)
from curituber.core.types import PostureMode
from curituber.tracking.face import estimate_gaze_xy, rotation_matrix_to_euler_deg
from curituber.tracking.hands import (
    HandTracker,
    _HandSlot,
    _SingleHandGuard,
    assign_detected_hands,
    estimate_hand_openness,
)
from curituber.tracking.pipeline import BodyFaceTracker


def test_hand_openness_and_wrist_assignment() -> None:
    open_hand = np.zeros((21, 3), dtype=np.float32)
    open_hand[9] = [0.0, -0.1, 0.0]
    for tip in (4, 8, 12, 16, 20):
        open_hand[tip] = [0.0, -0.2, 0.0]
    assert estimate_hand_openness(open_hand) > 0.85

    fist = np.zeros((21, 3), dtype=np.float32)
    fist[9] = [0.0, -0.1, 0.0]
    for tip in (4, 8, 12, 16, 20):
        fist[tip] = [0.0, -0.09, 0.0]
    assert estimate_hand_openness(fist) < 0.1

    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.zeros((33,), dtype=np.float32)
    pose_img[LEFT_WRIST] = [0.8, 0.5]
    pose_img[RIGHT_WRIST] = [0.2, 0.5]
    pose_vis[LEFT_WRIST] = 0.9
    pose_vis[RIGHT_WRIST] = 0.9

    fake_res = SimpleNamespace(
        hand_landmarks=[
            [SimpleNamespace(x=0.21, y=0.51)],
            [SimpleNamespace(x=0.79, y=0.49)],
        ],
        handedness=[[], []],
    )
    l_idx, r_idx = assign_detected_hands(fake_res, True, pose_img, pose_vis)
    assert l_idx == 1
    assert r_idx == 0

    # Si solo se ve una muñeca (ej. saludando sentado), debe emparejarla sin invertirla
    pose_vis[RIGHT_WRIST] = 0.0
    one_hand_res = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=0.78, y=0.52)]],
        handedness=[[SimpleNamespace(category_name="Left")]],
    )
    l_only, r_only = assign_detected_hands(one_hand_res, True, pose_img, pose_vis)
    assert l_only == 0
    assert r_only is None

    # Sin muñecas visibles: decide la lateralidad de HandLandmarker ("Left" -> left_idx)
    pose_vis[LEFT_WRIST] = 0.0
    fallback_res = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=0.75, y=0.5)], [SimpleNamespace(x=0.25, y=0.5)]],
        handedness=[
            [SimpleNamespace(category_name="Left")],
            [SimpleNamespace(category_name="Right")],
        ],
    )
    l_fb, r_fb = assign_detected_hands(fallback_res, False, pose_img, pose_vis)
    assert l_fb == 0
    assert r_fb == 1


def test_face_euler_and_gaze_helpers() -> None:
    assert len(BLENDSHAPE_KEYS) == 51
    assert "mouthFunnel" in BLENDSHAPE_KEYS
    assert "mouthPucker" in BLENDSHAPE_KEYS

    eye_rot = np.eye(3, dtype=np.float32)
    assert np.allclose(rotation_matrix_to_euler_deg(eye_rot), [0.0, 0.0, 0.0], atol=1e-4)

    ang = math.radians(30.0)
    rot_y = np.array(
        [
            [math.cos(ang), 0.0, math.sin(ang)],
            [0.0, 1.0, 0.0],
            [-math.sin(ang), 0.0, math.cos(ang)],
        ],
        dtype=np.float32,
    )
    euler = rotation_matrix_to_euler_deg(rot_y)
    assert math.isclose(float(euler[1]), 30.0, abs_tol=1e-2)

    gx, gy = estimate_gaze_xy(
        {
            "eyeLookOutLeft": 0.0,
            "eyeLookInLeft": 0.8,
            "eyeLookInRight": 0.0,
            "eyeLookOutRight": 0.8,
            "eyeLookUpLeft": 0.6,
            "eyeLookUpRight": 0.6,
            "eyeLookDownLeft": 0.0,
            "eyeLookDownRight": 0.0,
        }
    )
    assert gx < -0.7
    assert gy > 0.5


def test_tracker_smoke_on_blank_frame() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    with BodyFaceTracker(
        pose_variant="lite",
        enable_face=True,
        hands_mode="always",
        auto_download=False,
    ) as tracker:
        res = tracker.process_rgb(frame, timestamp_s=0.1, mic_mouth_open=0.65)
        assert res.pose_world.shape == (33, 3)
        assert res.pose_image.shape == (33, 2)
        assert res.pose_visibility.shape == (33,)
        assert res.left_hand_world.shape == (21, 3)
        assert res.right_hand_image.shape == (21, 2)
        assert res.face_image.shape == (FACE_LANDMARK_COUNT, 2)
        assert res.head_euler_deg.shape == (3,)
        assert len(res.face_blendshapes) == 51
        assert res.pose_detected is False
        assert res.face_detected is False
        assert res.left_hand_detected is False
        assert res.right_hand_detected is False
        assert res.posture.mode == PostureMode.NONE
        assert math.isclose(res.mic_mouth_open, 0.65, abs_tol=1e-4)
        assert math.isclose(res.mouth_open_effective, 0.65, abs_tol=1e-4)


def test_hand_hold_and_clap_continuity() -> None:
    # 1) Durante un aplauso en el centro las muñecas de Pose casi colisionan:
    # la continuidad temporal + lateralidad evita invertir izquierda y derecha.
    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.zeros((33,), dtype=np.float32)
    pose_img[LEFT_WRIST] = [0.505, 0.50]
    pose_img[RIGHT_WRIST] = [0.495, 0.50]
    pose_vis[LEFT_WRIST] = 0.85
    pose_vis[RIGHT_WRIST] = 0.85

    clap_res = SimpleNamespace(
        hand_landmarks=[
            [SimpleNamespace(x=0.51, y=0.50)],  # Detección 0 derecha en imagen -> left_idx
            [SimpleNamespace(x=0.49, y=0.50)],  # Detección 1 izquierda en imagen -> right_idx
        ],
        handedness=[
            [SimpleNamespace(category_name="Left")],
            [SimpleNamespace(category_name="Right")],
        ],
    )
    l_idx, r_idx = assign_detected_hands(
        clap_res,
        True,
        pose_img,
        pose_vis,
        prev_left_wrist=(0.56, 0.50),
        prev_right_wrist=(0.44, 0.50),
    )
    assert l_idx == 0
    assert r_idx == 1

    # 2) Si una mano se pierde <= 0.22s por blur de movimiento rápido, _HandSlot la retiene.
    slot = _HandSlot()
    hand_lms = [SimpleNamespace(x=0.55, y=0.45, z=0.0) for _ in range(21)]
    hand_lms[9] = SimpleNamespace(x=0.55, y=0.35, z=0.0)
    res_ok = SimpleNamespace(hand_landmarks=[hand_lms], hand_world_landmarks=[hand_lms])

    det1, _, _, _ = slot.update(res_ok, 0, ts_s=1.00)
    assert det1 is True
    det_hold, _, img_hold, _ = slot.update(res_ok, None, ts_s=1.10)
    assert det_hold is True
    assert abs(float(img_hold[0, 0]) - 0.55) < 1e-4

    # Tras > 0.22s sin detección se limpia normalmente.
    det_lost, _, _, _ = slot.update(res_ok, None, ts_s=1.35)
    assert det_lost is False


def test_camera_decode_and_async_reader(monkeypatch) -> None:
    src = np.zeros((16, 24, 3), dtype=np.uint8)
    src[0, 0] = [
        10,
        20,
        200,
    ]  # BGR -> en espejo queda en esquina superior derecha RGB=[200, 20, 10]
    bgr, buf_bgr, buf_rgb = _decode_bgr_rgb(src, mirror=True, bgr_buf=None, rgb_buf=None)
    assert bgr is buf_bgr
    assert tuple(buf_rgb[0, -1]) == (200, 20, 10)

    class _FakeCap:
        def __init__(self, frames_limit: int = 3) -> None:
            self.n = 0
            self.limit = frames_limit

        def isOpened(self) -> bool:
            return True

        def set(self, *_: object) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == 3:
                return 24.0
            if prop == 4:
                return 16.0
            return 30.0

        def read(self):
            if self.n >= self.limit:
                return False, None
            self.n += 1
            frame = np.full((16, 24, 3), self.n, dtype=np.uint8)
            return True, frame

        def release(self) -> None:
            return None

    import curituber.capture.camera as cam_mod

    monkeypatch.setattr(cam_mod.cv2, "VideoCapture", lambda *args, **kwargs: _FakeCap(3))
    with WebcamCapture(
        CameraConfig(width=24, height=16, lock_framerate=False, async_capture=True)
    ) as cam:
        pair = cam.read_rgb()
        assert pair is not None
        assert pair[1].shape == (16, 24, 3)


def test_discover_physical_cameras_skips_virtual_and_auto_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import curituber.capture.camera as cam_mod
    from curituber.capture.camera import discover_physical_cameras

    sys_v = tmp_path / "sys_video"
    dev_d = tmp_path / "dev"
    sys_v.mkdir()
    dev_d.mkdir()

    # video10 es virtual (v4l2loopback) -> debe ignorarse aunque tenga menor índice/nombre
    v10 = sys_v / "video10"
    v10.mkdir()
    (v10 / "name").write_text("Curituber\n", encoding="utf-8")
    (dev_d / "video10").write_text("", encoding="utf-8")

    # video1 es cámara física (index 0) y video2 es nodo auxiliar de metadatos (index 1); video0 no existe
    uvc = tmp_path / "uvcvideo"
    uvc.mkdir()
    for n, idx_val in ((2, 1), (1, 0)):
        entry = sys_v / f"video{n}"
        (entry / "device").mkdir(parents=True)
        (entry / "device" / "driver").symlink_to(uvc)
        (entry / "index").write_text(f"{idx_val}\n", encoding="utf-8")
        (entry / "name").write_text("HP Wide Vision\n", encoding="utf-8")
        (dev_d / f"video{n}").write_text("", encoding="utf-8")

    monkeypatch.setattr(cam_mod.sys, "platform", "linux")
    cams = discover_physical_cameras(sys_video_dir=sys_v, dev_dir=dev_d)
    assert cams == [(1, "HP Wide Vision"), (2, "HP Wide Vision")]

    # Fallback automático cuando `device=0` o `"auto"` y solo `1` abre
    monkeypatch.setattr(cam_mod, "discover_physical_cameras", lambda: cams)

    class _OnlyOneCap:
        def __init__(self, dev: int | str, *_a: object) -> None:
            self._ok = dev == 1

        def isOpened(self) -> bool:
            return self._ok

        def set(self, *_a: object) -> bool:
            return True

        def get(self, prop: int) -> float:
            return (
                640.0
                if prop == cam_mod.cv2.CAP_PROP_FRAME_WIDTH
                else 480.0
                if prop == cam_mod.cv2.CAP_PROP_FRAME_HEIGHT
                else 30.0
            )

        def read(self):
            return True, np.zeros((16, 24, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr(cam_mod.cv2, "VideoCapture", lambda dev, *_a: _OnlyOneCap(dev))
    with WebcamCapture(CameraConfig(device=0, lock_framerate=False, async_capture=False)) as cam:
        assert cam.actual_device == 1


def test_hand_crossing_anatomy_velocity_and_optimal_2x2() -> None:
    def _make_hand_lms(wx: float, wy: float, px: float, py: float) -> list:
        pts = [SimpleNamespace(x=wx, y=wy, z=0.0) for _ in range(21)]
        pts[9] = SimpleNamespace(x=px, y=py, z=0.0)
        return pts

    # Caso 1: Brazos cruzados frente al pecho:
    # Codo izquierdo (0.72, 0.62) manda la palma hacia derecha de pantalla/izquierda del usuario (x: 0.44, dedos a 0.36)
    # Codo derecho (0.28, 0.62) manda la palma hacia el lado opuesto (x: 0.56, dedos a 0.64)
    # Aunque las muñecas Pose estén colapsadas en el centro y MediaPipe dude en handedness (score=0.52),
    # la alineación codo->muñeca->palma + costo global 2x2 debe emparejar sin invertir.
    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.zeros((33,), dtype=np.float32)
    pose_img[LEFT_ELBOW] = [0.72, 0.62]
    pose_img[RIGHT_ELBOW] = [0.28, 0.62]
    pose_img[LEFT_WRIST] = [0.50, 0.50]  # Muñecas Pose colisionadas e invertidas levemente
    pose_img[RIGHT_WRIST] = [0.50, 0.50]
    pose_vis[LEFT_ELBOW] = 0.9
    pose_vis[RIGHT_ELBOW] = 0.9
    pose_vis[LEFT_WRIST] = 0.8
    pose_vis[RIGHT_WRIST] = 0.8

    crossed_res = SimpleNamespace(
        hand_landmarks=[
            _make_hand_lms(0.56, 0.50, 0.64, 0.44),  # Viene del codo derecho (0.28 -> 0.56 -> 0.64)
            _make_hand_lms(
                0.44, 0.50, 0.36, 0.44
            ),  # Viene del codo izquierdo (0.72 -> 0.44 -> 0.36)
        ],
        handedness=[
            [SimpleNamespace(category_name="Left", score=0.52)],  # Etiqueta ruidosa/invertida
            [SimpleNamespace(category_name="Right", score=0.52)],
        ],
    )
    l_idx, r_idx = assign_detected_hands(
        crossed_res,
        True,
        pose_img,
        pose_vis,
        prev_left_wrist=(0.50, 0.50),
        prev_right_wrist=(0.50, 0.50),
    )
    assert l_idx == 1
    assert r_idx == 0

    # Caso 2: Predicción de trayectoria por velocidad en _HandSlot durante un cruce
    slot = _HandSlot()
    lms_a = _make_hand_lms(0.60, 0.50, 0.55, 0.42)
    lms_b = _make_hand_lms(0.54, 0.50, 0.49, 0.42)
    slot.update(SimpleNamespace(hand_landmarks=[lms_a], hand_world_landmarks=[lms_a]), 0, ts_s=1.00)
    _, _, smooth_b, _ = slot.update(
        SimpleNamespace(hand_landmarks=[lms_b], hand_world_landmarks=[lms_b]), 0, ts_s=1.033
    )
    pred_x, _ = slot.predict_wrist_xy(1.066) or (1.0, 1.0)
    assert pred_x < float(smooth_b[0, 0]) - 0.008  # Proyecta el cruce hacia -X respecto a smooth_b

    # Caso 3: Recuperación si prev_wrist quedó temporalmente del lado contrario: Pose+anatomía+handedness deshacen el swap
    pose_img[LEFT_WRIST] = [0.68, 0.52]
    pose_img[RIGHT_WRIST] = [0.32, 0.52]
    separated_res = SimpleNamespace(
        hand_landmarks=[
            _make_hand_lms(0.67, 0.51, 0.65, 0.41),
            _make_hand_lms(0.33, 0.51, 0.35, 0.41),
        ],
        handedness=[
            [SimpleNamespace(category_name="Left", score=0.95)],
            [SimpleNamespace(category_name="Right", score=0.95)],
        ],
    )
    l_rec, r_rec = assign_detected_hands(
        separated_res,
        True,
        pose_img,
        pose_vis,
        prev_left_wrist=(0.48, 0.50),
        prev_right_wrist=(0.52, 0.50),
    )
    assert l_rec == 0
    assert r_rec == 1


def _hand_lms(wx: float, wy: float, px: float, py: float) -> list:
    """Mano sintética: muñeca en (wx, wy) y nudillo medio en (px, py)."""
    pts = [SimpleNamespace(x=wx, y=wy, z=0.0) for _ in range(21)]
    pts[9] = SimpleNamespace(x=px, y=py, z=0.0)
    return pts


def test_crossed_hands_close_together_keep_their_side() -> None:
    # Regresión: la etiqueta de MediaPipe >= 1.3 es anatómica (igual que Pose). Leída al revés,
    # pesaba más que la posición y cambiaba las manos en cuanto se acercaban o cruzaban.
    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.full((33,), 0.9, dtype=np.float32)
    pose_img[LEFT_ELBOW] = [0.66, 0.64]
    pose_img[RIGHT_ELBOW] = [0.34, 0.64]
    pose_img[LEFT_WRIST] = [0.43, 0.54]  # Brazos cruzados: la izquierda queda a la izquierda
    pose_img[RIGHT_WRIST] = [0.57, 0.58]

    # Dedos hacia arriba: la orientación de la palma no delata de qué brazo viene cada mano.
    left_lms = _hand_lms(0.43, 0.54, 0.43, 0.46)
    right_lms = _hand_lms(0.57, 0.58, 0.57, 0.50)
    left_label = [SimpleNamespace(category_name="Left", score=0.97)]
    right_label = [SimpleNamespace(category_name="Right", score=0.97)]

    for prev_l, prev_r in ((None, None), ((0.43, 0.54), (0.57, 0.58))):
        # El orden en que MediaPipe entrega las manos no debe influir.
        for lms, labels, expected in (
            ([left_lms, right_lms], [left_label, right_label], (0, 1)),
            ([right_lms, left_lms], [right_label, left_label], (1, 0)),
        ):
            res = SimpleNamespace(hand_landmarks=lms, handedness=labels)
            assert (
                assign_detected_hands(
                    res, True, pose_img, pose_vis, prev_left_wrist=prev_l, prev_right_wrist=prev_r
                )
                == expected
            )


def test_single_hand_crossing_near_other_elbow_keeps_side() -> None:
    # La mano izquierda cruza y pasa junto al codo derecho mientras la muñeca derecha está oculta.
    tracker = HandTracker(get_models_dir() / MODEL_SPECS["hand"].filename)
    try:
        pose_img = np.zeros((33, 2), dtype=np.float32)
        pose_vis = np.full((33,), 0.9, dtype=np.float32)
        pose_vis[RIGHT_WRIST] = 0.1
        pose_img[RIGHT_ELBOW] = [0.30, 0.52]

        n = 20
        for k in range(n + 10):
            x = 0.70 - 0.42 * min(1.0, k / n)
            pose_img[LEFT_WRIST] = [x, 0.50]
            pose_img[LEFT_ELBOW] = [x + 0.22, 0.62]
            lms = _hand_lms(x, 0.50, x - 0.08, 0.46)
            # Un frame suelto de lateralidad equivocada justo al pasar junto al otro codo.
            label = "Right" if k == n else "Left"
            res = SimpleNamespace(
                hand_landmarks=[lms],
                hand_world_landmarks=[lms],
                handedness=[[SimpleNamespace(category_name=label, score=0.95)]],
            )
            out = tracker.stabilize(res, 1.0 + k / 30.0, True, pose_img, pose_vis)
            assert out.left_detected is True
            assert out.right_detected is False
    finally:
        tracker.close()


def test_single_hand_guard_confirms_sustained_side_change() -> None:
    guard = _SingleHandGuard()
    prev_l, prev_r = (0.30, 0.50), None

    # Un cambio aislado se ignora y no se acumula con el siguiente.
    assert guard.resolve((0.30, 0.50), (None, 0), prev_l, prev_r) == (0, None)
    assert guard.resolve((0.30, 0.50), (0, None), prev_l, prev_r) == (0, None)

    # Solo se acepta al repetirse CONFIRM_FRAMES veces seguidas.
    for _ in range(_SingleHandGuard.CONFIRM_FRAMES - 1):
        assert guard.resolve((0.30, 0.50), (None, 0), prev_l, prev_r) == (0, None)
    assert guard.resolve((0.30, 0.50), (None, 0), prev_l, prev_r) == (None, 0)

    # Una mano lejos de la trayectoria previa es otra mano: se respeta de inmediato.
    assert guard.resolve((0.80, 0.50), (None, 0), prev_l, prev_r) == (None, 0)


def test_wide_cross_zone_keeps_sides() -> None:
    # Sin penalización el_d2: manos muy cruzadas (izq en 0.30 cerca del codo der, der en 0.70 cerca del codo izq)
    # no deben invertirse aunque las muñecas de Pose queden ambiguas en el centro.
    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.full((33,), 0.85, dtype=np.float32)
    pose_img[LEFT_ELBOW] = [0.74, 0.62]
    pose_img[RIGHT_ELBOW] = [0.26, 0.62]
    pose_img[LEFT_WRIST] = [0.46, 0.54]
    pose_img[RIGHT_WRIST] = [0.54, 0.54]

    wide_cross = SimpleNamespace(
        hand_landmarks=[
            _hand_lms(0.70, 0.54, 0.78, 0.48),  # Mano derecha que cruzó hasta +X
            _hand_lms(0.30, 0.54, 0.22, 0.48),  # Mano izquierda que cruzó hasta -X
        ],
        handedness=[
            [SimpleNamespace(category_name="Right", score=0.92)],
            [SimpleNamespace(category_name="Left", score=0.92)],
        ],
    )
    l_idx, r_idx = assign_detected_hands(
        wide_cross,
        True,
        pose_img,
        pose_vis,
        prev_left_wrist=(0.34, 0.54),
        prev_right_wrist=(0.66, 0.54),
    )
    assert l_idx == 1
    assert r_idx == 0


def test_fast_wave_coasting_and_reacquisition() -> None:
    # Durante un saludo rápido (desplazamiento lateral veloz) con 2 frames perdidos por motion blur,
    # _HandSlot proyecta suavemente la trayectoria sin quedarse congelado y reengancha sin perder el lado.
    slot = _HandSlot()
    xs = [0.60, 0.68, 0.76]
    last_x = 0.0
    for k, wx in enumerate(xs):
        lms = _hand_lms(wx, 0.34, wx, 0.25)
        res = SimpleNamespace(hand_landmarks=[lms], hand_world_landmarks=[lms])
        det, _, sm_img, _ = slot.update(res, 0, ts_s=1.0 + k / 30.0)
        assert det is True
        last_x = float(sm_img[0, 0])

    # Corte breve por blur (66 ms después): debe deslizarse en la dirección del saludo en vez de congelar.
    det_coast, _, coast_img, _ = slot.update(None, None, ts_s=1.0 + 4 / 30.0)
    assert det_coast is True
    assert float(coast_img[0, 0]) > last_x + 0.015

    # Reaparece tras un salto brusco de 0.38 en el otro extremo manteniendo Pose cerca o codo de ancla.
    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.full((33,), 0.85, dtype=np.float32)
    pose_img[LEFT_ELBOW] = [0.72, 0.54]
    pose_img[LEFT_WRIST] = [0.88, 0.34]
    pred_left = slot.predict_wrist_xy(1.0 + 5 / 30.0)
    assert pred_left is not None and pred_left[0] > last_x

    reacq_lms = _hand_lms(0.90, 0.34, 0.90, 0.25)
    reacq_res = SimpleNamespace(
        hand_landmarks=[reacq_lms],
        handedness=[[SimpleNamespace(category_name="Left", score=0.70)]],
    )
    l_idx, r_idx = assign_detected_hands(
        reacq_res,
        True,
        pose_img,
        pose_vis,
        prev_left_wrist=pred_left,
        prev_right_wrist=(0.30, 0.65),
    )
    assert l_idx == 0 and r_idx is None


def test_joined_prayer_hands_rescue_single_detection_and_release() -> None:
    tracker = HandTracker(get_models_dir() / MODEL_SPECS["hand"].filename)
    try:
        pose_img = np.zeros((33, 2), dtype=np.float32)
        pose_vis = np.full((33,), 0.85, dtype=np.float32)

        # 1) Ambas manos se acercan hasta juntarse en el centro (rezo / aplauso)
        for k, (lx, rx) in enumerate(((0.56, 0.44), (0.52, 0.48), (0.50, 0.50))):
            pose_img[LEFT_WRIST] = [lx, 0.54]
            pose_img[RIGHT_WRIST] = [rx, 0.54]
            res2 = SimpleNamespace(
                hand_landmarks=[_hand_lms(lx, 0.54, lx, 0.45), _hand_lms(rx, 0.54, rx, 0.45)],
                hand_world_landmarks=[_hand_lms(lx, 0.54, lx, 0.45), _hand_lms(rx, 0.54, rx, 0.45)],
                handedness=[
                    [SimpleNamespace(category_name="Left", score=0.90)],
                    [SimpleNamespace(category_name="Right", score=0.90)],
                ],
            )
            out = tracker.stabilize(res2, 1.0 + k / 30.0, True, pose_img, pose_vis)
            assert out.left_detected and out.right_detected

        # 2) Una palma tapa a la otra: MediaPipe entrega solo 1 mano durante 0.50s (> HOLD_WINDOW_S)
        pose_img[LEFT_WRIST] = [0.50, 0.54]
        pose_img[RIGHT_WRIST] = [0.50, 0.54]
        merged = SimpleNamespace(
            hand_landmarks=[_hand_lms(0.50, 0.54, 0.50, 0.45)],
            hand_world_landmarks=[_hand_lms(0.0, 0.08, 0.0, -0.02)],
            handedness=[[SimpleNamespace(category_name="Left", score=0.88)]],
        )
        for step in range(3, 18):
            out = tracker.stabilize(merged, 1.0 + step / 30.0, True, pose_img, pose_vis)
            assert out.left_detected is True and out.right_detected is True
            assert out.left_live is True and out.right_live is True
            assert abs(float(out.left_image[0, 0]) - float(out.right_image[0, 0])) < 0.05
        assert abs(float(out.left_image[0, 0]) - float(out.right_image[0, 0])) < 0.01

        # 3) Al separar los brazos en Pose, la clonación se desactiva y suelta tras HOLD_WINDOW_S.
        pose_img[LEFT_WRIST] = [0.68, 0.54]
        pose_img[RIGHT_WRIST] = [0.32, 0.54]
        left_only = SimpleNamespace(
            hand_landmarks=[_hand_lms(0.68, 0.54, 0.68, 0.45)],
            hand_world_landmarks=[_hand_lms(0.0, 0.08, 0.0, -0.02)],
            handedness=[[SimpleNamespace(category_name="Left", score=0.95)]],
        )
        out_sep = tracker.stabilize(left_only, 2.0, True, pose_img, pose_vis)
        assert out_sep.left_detected is True
        assert out_sep.right_detected is False
    finally:
        tracker.close()
