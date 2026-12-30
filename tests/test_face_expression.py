"""Gestos de la boca en vivo: traducción de MediaPipe, cara neutra, suavizado y apertura por labios."""

from __future__ import annotations

import numpy as np
import pytest

from curituber.core.math3d import quat_identity
from curituber.core.topology import BLENDSHAPE_KEYS
from curituber.core.types import AvatarPose, CalibrationState, MouthShape
from curituber.retarget.face_expression import capture_face_neutral, face_expression
from curituber.retarget.skeleton import CANONICAL_BONES
from curituber.retarget.smoothing import PoseTransitionSmoother
from curituber.retarget.solver import HumanoidRetargeter
from curituber.tracking.mouth import lip_gap_ratio, openness_from_lips
from test_retarget import _make_tracking_frame


def _bs(**values: float) -> dict[str, float]:
    out = {k: 0.0 for k in BLENDSHAPE_KEYS}
    out.update(values)
    return out


def test_without_gestures_mouth_and_smile_pass_through_unchanged() -> None:
    # El modo video solo da apertura (y sonrisa 0): la boca queda como antes.
    expr = face_expression({"jawOpen": 0.4, "mouthSmileLeft": 0.0}, 0.37)
    assert expr.mouth_open == 0.37 and expr.smile == 0.0
    assert expr.shape == MouthShape()
    expr = face_expression(_bs(mouthSmileLeft=0.6, mouthSmileRight=0.2), 0.5)
    assert expr.smile == pytest.approx(0.4)


def test_each_gesture_maps_to_its_own_shape() -> None:
    assert face_expression(_bs(mouthPucker=0.9), 0.0).shape.pucker == 1.0
    assert face_expression(_bs(mouthFunnel=0.6), 0.3).shape.pucker == 1.0  # «O» abierta
    assert face_expression(_bs(mouthStretchLeft=0.4, mouthStretchRight=0.4), 0.0).shape.stretch == 1.0
    assert face_expression(_bs(mouthFrownLeft=0.4, mouthFrownRight=0.4), 0.0).shape.frown == 1.0
    assert face_expression(_bs(mouthLeft=0.65), 0.0).shape.side == 1.0
    assert face_expression(_bs(mouthRight=0.65), 0.0).shape.side == -1.0
    # Ruido (por debajo de cada umbral; caras serias dan comisuras abajo ~0,1): boca en reposo.
    noise = _bs(mouthPucker=0.08, mouthStretchLeft=0.05, mouthFrownLeft=0.11, mouthFrownRight=0.11,
                mouthLeft=0.18)  # fmt: skip
    assert face_expression(noise, 0.0).shape == MouthShape()


def test_lopsided_smile_tilts_only_past_a_small_difference() -> None:
    assert face_expression(_bs(mouthSmileLeft=0.55, mouthSmileRight=0.45), 0.0).shape.smile_tilt == 0.0
    smirk = face_expression(_bs(mouthSmileLeft=0.8, mouthSmileRight=0.1), 0.0)
    assert smirk.shape.smile_tilt == pytest.approx(0.35 - 0.06)
    assert face_expression(_bs(mouthSmileRight=0.8), 0.0).shape.smile_tilt < 0.0


def test_contradicting_gestures_do_not_fight() -> None:
    sad_smile = face_expression(_bs(mouthSmileLeft=1.0, mouthSmileRight=1.0, mouthFrownLeft=0.4,
                                    mouthFrownRight=0.4), 0.0)  # fmt: skip
    assert sad_smile.shape.frown == 0.0
    kiss = face_expression(_bs(mouthPucker=0.9, mouthStretchLeft=0.4, mouthStretchRight=0.4), 0.0)
    assert kiss.shape.pucker == 1.0 and kiss.shape.stretch == 0.0


def test_mouth_to_the_side_fades_when_the_head_turns_or_tilts() -> None:
    bs = _bs(mouthLeft=0.65)
    assert face_expression(bs, 0.0, head_yaw_deg=10.0, head_roll_deg=5.0).shape.side == 1.0
    assert face_expression(bs, 0.0, head_yaw_deg=-25.0).shape.side == pytest.approx(0.5)
    assert face_expression(bs, 0.0, head_yaw_deg=40.0).shape.side == 0.0
    assert face_expression(bs, 0.0, head_roll_deg=-14.0).shape.side == pytest.approx(0.5)
    assert face_expression(bs, 0.0, head_roll_deg=25.0).shape.side == 0.0


def test_neutral_face_is_subtracted_and_the_rest_rescaled() -> None:
    neutral = {"mouthSmileLeft": 0.3, "mouthSmileRight": 0.3, "mouthPucker": 0.2, "mouthOpen": 0.1}
    resting = face_expression(_bs(mouthSmileLeft=0.3, mouthSmileRight=0.3, mouthPucker=0.2), 0.1, neutral)
    assert resting.smile == 0.0 and resting.mouth_open == 0.0 and resting.shape == MouthShape()
    smiling = face_expression(_bs(mouthSmileLeft=1.0, mouthSmileRight=1.0), 0.55, neutral)
    assert smiling.smile == pytest.approx(1.0) and smiling.mouth_open == pytest.approx(0.5)
    # Calibrar en mitad de un gesto muy marcado no lo anula del todo.
    capped = face_expression(_bs(mouthPucker=1.0), 0.0, {"mouthPucker": 0.9})
    assert capped.shape.pucker == 1.0


def test_capture_neutral_needs_a_visible_face() -> None:
    tf = _make_tracking_frame()
    tf.face_blendshapes["mouthSmileLeft"] = 0.25
    tf.face_mouth_open = 0.08
    neutral = capture_face_neutral(tf)
    assert neutral is not None and neutral["mouthSmileLeft"] == 0.25 and neutral["mouthOpen"] == 0.08
    tf.face_detected = False
    assert capture_face_neutral(tf) is None


def test_solver_sends_gestures_and_calibration_to_the_pose() -> None:
    tf = _make_tracking_frame()
    tf.face_blendshapes.update(mouthPucker=0.9, mouthSmileLeft=0.3, mouthSmileRight=0.3)
    pose = HumanoidRetargeter().solve(tf)
    assert pose.mouth_shape.pucker == pytest.approx(1.0)
    assert pose.smile == pytest.approx(0.3) and pose.mouth_open == pytest.approx(0.5)

    cal = CalibrationState(face_neutral={"mouthSmileLeft": 0.3, "mouthSmileRight": 0.3})
    calibrated = HumanoidRetargeter().solve(tf, calibration=cal)
    assert calibrated.smile == pytest.approx(0.0)


def test_smoother_follows_speech_gestures_fast_and_seeds_them() -> None:
    def _pose(shape: MouthShape) -> AvatarPose:
        return AvatarPose(np.zeros(3, np.float32), {b: quat_identity() for b in CANONICAL_BONES},
                          0.0, 0.0, 0.0, 0.0, (0.0, 0.0), 0.0, 0.0, 0.0, mouth_shape=shape)  # fmt: skip

    sm = PoseTransitionSmoother()
    first = sm.update(_pose(MouthShape(pucker=0.8, side=-0.5)), 0.0)
    assert first.mouth_shape.pucker == 0.8 and first.mouth_shape.side == -0.5
    target = MouthShape(smile_tilt=1.0, pucker=0.0, stretch=1.0, frown=1.0, side=0.5)
    out = sm.update(_pose(target), 1.0 / 30.0)
    # Los gestos del habla avanzan más por frame que la sonrisa torcida y las comisuras abajo.
    assert out.mouth_shape.stretch > out.mouth_shape.frown > 0.0
    assert out.mouth_shape.stretch > out.mouth_shape.smile_tilt > 0.0
    for i in range(2, 32):  # Un segundo después llega al gesto pedido
        out = sm.update(_pose(target), i / 30.0)
    got = out.mouth_shape
    assert (got.smile_tilt, got.pucker, got.stretch, got.frown, got.side) == pytest.approx(
        (1.0, 0.0, 1.0, 1.0, 0.5), abs=1e-3
    )


def test_live_opening_sees_a_wide_mouth_even_when_jaw_open_misses_it() -> None:
    pts = np.zeros((478, 3), dtype=np.float32)
    pts[78], pts[308] = (40.0, 100.0, 0.0), (80.0, 100.0, 0.0)  # Boca de 40 px de ancho
    pts[13], pts[14] = (60.0, 96.0, 0.0), (60.0, 118.0, 0.0)  # Labios separados 22 px
    ratio = lip_gap_ratio(pts)
    assert ratio == pytest.approx(0.55)
    assert openness_from_lips(ratio, {"jawOpen": 0.02}) > 0.9  # Cabeza echada atrás
    assert openness_from_lips(0.03, {"jawOpen": 0.02}) == 0.0  # Boca cerrada
