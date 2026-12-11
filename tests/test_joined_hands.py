"""Pruebas de manos juntas (rezar, aplaudir): MediaPipe las funde en una y luego deja de verlas."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from curituber.assets.models import MODEL_SPECS, get_models_dir
from curituber.core.math3d import quat_from_axis_angle
from curituber.core.topology import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.core.types import AvatarPose
from curituber.retarget.smoothing import PoseTransitionSmoother
from curituber.tracking.hands import HandsOutput, HandTracker, _HandSlot
from curituber.tracking.joined_hands import JoinedHands, JoinMode, match_wrists
from curituber.tracking.wrist_guard import PoseWristGuard


FPS = 30.0
ASPECT = 4.0 / 3.0
SHOULDERS = 0.28
APART = ((0.66, 0.60), (0.34, 0.60))
TOGETHER = ((0.54, 0.60), (0.46, 0.60))
# Dirección muñeca -> nudillo medio en mundo: dedos arriba, inclinados hacia la otra mano.
UP = {"left": (-0.02, -0.09, -0.01), "right": (0.02, -0.09, -0.01)}
FORWARD = (0.0, -0.01, -0.09)


def _points(wrist: tuple, direction: tuple) -> list[SimpleNamespace]:
    """21 landmarks en línea desde la muñeca; el índice 9 queda en `direction`."""
    origin, step = np.array((*wrist, 0.0)[:3]), np.array(direction) / 9.0
    return [SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in (origin + step * j for j in range(21))]


def _result(*hands: tuple[str, tuple, tuple]) -> SimpleNamespace:
    """HandLandmarkerResult con las manos (lado, muñeca, dirección) indicadas."""
    return SimpleNamespace(
        hand_landmarks=[_points(wrist, direction) for _, wrist, direction in hands],
        hand_world_landmarks=[_points((0.0, 0.0), direction) for _, _, direction in hands],
        handedness=[
            [SimpleNamespace(category_name=side.capitalize(), score=0.9)] for side, _, _ in hands
        ],
    )


def _both(wrists: tuple) -> SimpleNamespace:
    return _result(("left", wrists[0], UP["left"]), ("right", wrists[1], UP["right"]))


class _Runner:
    """Avanza HandTracker.stabilize con Pose siempre correcta."""

    def __init__(self, tracker: HandTracker) -> None:
        self.tracker = tracker
        self.ts = 1.0

    def step(
        self, res: SimpleNamespace, wrists: tuple, frames: int = 1, vis: float = 0.9
    ) -> HandsOutput:
        pose = np.zeros((33, 2), dtype=np.float32)
        pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER] = (0.64, 0.35), (0.36, 0.35)
        pose[LEFT_ELBOW], pose[RIGHT_ELBOW] = (0.68, 0.70), (0.32, 0.70)
        pose[LEFT_WRIST], pose[RIGHT_WRIST] = wrists
        visibility = np.full((33,), 0.9, dtype=np.float32)
        visibility[[LEFT_WRIST, RIGHT_WRIST]] = vis
        out = None
        for _ in range(frames):
            self.ts += 1.0 / FPS
            out = self.tracker.stabilize(res, self.ts, True, pose, visibility, ASPECT)
        assert out is not None
        return out

    def approach(self) -> HandsOutput:
        """Las dos manos, bien detectadas, van de separadas a juntas."""
        for t in np.linspace(0.0, 1.0, 12):
            wrists = tuple(
                tuple((1.0 - t) * np.array(a) + t * np.array(b))
                for a, b in zip(APART, TOGETHER, strict=True)
            )
            out = self.step(_both(wrists), wrists)
        return out


@pytest.fixture(scope="module")
def _shared_tracker():
    tracker = HandTracker(get_models_dir() / MODEL_SPECS["hand"].filename)
    yield tracker
    tracker.close()


@pytest.fixture
def runner(_shared_tracker: HandTracker) -> _Runner:
    _shared_tracker.reset()
    return _Runner(_shared_tracker)


def _fingers(world: np.ndarray) -> np.ndarray:
    direction = world[9] - world[0]
    return direction / np.linalg.norm(direction)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    b = np.asarray(b) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def _assert_praying(out: HandsOutput, wrists: tuple = TOGETHER) -> None:
    assert out.left_detected and out.right_detected
    assert _angle_deg(_fingers(out.left_world), UP["left"]) < 15.0
    assert _angle_deg(_fingers(out.right_world), UP["right"]) < 15.0
    assert np.allclose(out.left_image[0], wrists[0], atol=0.015)
    assert np.allclose(out.right_image[0], wrists[1], atol=0.015)


def test_prayer_survives_when_detector_stops_seeing_both_hands(runner: _Runner) -> None:
    runner.approach()
    merged = _result(("left", (0.48, 0.58), (0.02, -0.06, -0.06)))
    _assert_praying(runner.step(merged, TOGETHER, frames=15))  # Primero las funde en una...
    _assert_praying(runner.step(_result(), TOGETHER, frames=90))  # ...y luego no ve ninguna 3 s.


def test_held_hands_follow_pose_wrists(runner: _Runner) -> None:
    runner.approach()
    runner.step(_result(), TOGETHER, frames=10)
    raised = tuple((x, y - 0.20) for x, y in TOGETHER)
    _assert_praying(runner.step(_result(), raised, frames=20), raised)


def test_merged_detection_does_not_drag_the_other_hand(runner: _Runner) -> None:
    # Dos detecciones sobre la misma mano: Pose sigue viendo las muñecas separadas.
    runner.approach()
    duplicated = _result(
        ("left", (0.47, 0.58), (0.02, -0.06, -0.06)), ("right", (0.46, 0.58), (0.02, -0.06, -0.06))
    )
    _assert_praying(runner.step(duplicated, TOGETHER, frames=30))


def test_hands_release_when_they_separate(runner: _Runner) -> None:
    runner.approach()
    runner.step(_result(), TOGETHER, frames=30)
    out = runner.step(_result(), APART, frames=15)
    assert not out.left_detected and not out.right_detected

    out = runner.step(_both(APART), APART, frames=10)
    assert np.allclose(out.left_image[0], APART[0], atol=0.015)
    assert np.allclose(out.right_image[0], APART[1], atol=0.015)


def test_only_hand_seen_shapes_both_when_prayer_starts_hidden(runner: _Runner) -> None:
    out = runner.step(_result(("left", TOGETHER[0], UP["left"])), TOGETHER, frames=10)
    _assert_praying(out)


def test_joined_hands_can_turn_with_a_single_detection(runner: _Runner) -> None:
    runner.approach()
    pointing = _result(("left", TOGETHER[0], FORWARD))
    runner.step(pointing, TOGETHER, frames=4)
    out = runner.step(pointing, TOGETHER, frames=30)
    assert _angle_deg(_fingers(out.left_world), FORWARD) < 15.0
    assert _angle_deg(_fingers(out.right_world), FORWARD) < 15.0


def test_missing_hands_are_not_invented(runner: _Runner) -> None:
    # Muñecas de Pose juntas (brazos caídos, manos fuera de vista) sin haber visto ninguna mano.
    out = runner.step(_result(), TOGETHER, frames=20)
    assert not out.left_detected and not out.right_detected

    # Pose deja las muñecas al centro pero la mano visible está lejos: no es un contacto.
    far = _result(("left", (0.25, 0.55), UP["left"]))
    out = runner.step(far, TOGETHER, frames=20)
    assert out.left_detected != out.right_detected


def test_blind_contact_expires(runner: _Runner) -> None:
    runner.approach()
    out = runner.step(_result(), TOGETHER, frames=10, vis=0.1)
    assert out.left_detected and out.right_detected
    out = runner.step(_result(), TOGETHER, frames=60, vis=0.1)
    assert not out.left_detected and not out.right_detected


def test_contact_uses_hysteresis() -> None:
    def mode_at(joined: JoinedHands, gap: float) -> JoinMode:
        wrists = ((0.5 + gap / 2.0, 0.6), (0.5 - gap / 2.0, 0.6))
        seen = [wrists[0]]
        return joined.update(1.0, seen, wrists, None, shoulder_width=SHOULDERS, aspect=ASPECT)

    middle = SHOULDERS * 0.51
    fresh = JoinedHands()
    assert mode_at(fresh, middle) is JoinMode.NORMAL
    assert mode_at(fresh, SHOULDERS * 0.30) is JoinMode.HOLD
    assert mode_at(fresh, middle) is JoinMode.HOLD
    assert mode_at(fresh, SHOULDERS * 0.70) is JoinMode.NORMAL


def test_pose_wrists_are_matched_to_the_nearest_hand() -> None:
    left, right = TOGETHER
    assert match_wrists((left, right), TOGETHER) == (left, right)
    assert match_wrists((right, left), TOGETHER) == (left, right)


@pytest.mark.parametrize("fps", [15, 20, 30])
@pytest.mark.parametrize("rate", [2.0, 3.0, 4.0])
def test_wrist_guard_ignores_clap_rebound(fps: int, rate: float) -> None:
    # Al rebotar, la predicción hace que las manos se atraviesen; no es un intercambio de Pose.
    for phase in np.linspace(0.0, 0.9, 5):
        guard = PoseWristGuard()
        for k in range(3 * fps):
            t = (k + phase) / fps
            spread = max(0.0, abs(np.sin(np.pi * rate * t)) - 0.25)
            image = np.zeros((33, 2), dtype=np.float32)
            image[LEFT_WRIST] = (0.535 + 0.2 * spread, 0.6)
            image[RIGHT_WRIST] = (0.465 - 0.2 * spread, 0.6)
            image[LEFT_ELBOW], image[RIGHT_ELBOW] = (0.66, 0.8), (0.34, 0.8)
            world = np.zeros((33, 3), dtype=np.float32)
            assert guard.apply(image, world, np.full((33,), 0.9), 1.0 + t) is False


def test_limb_filters_let_claps_close() -> None:
    # Con la velocidad filtrada a 1 Hz el vaivén promedia cero y las manos nunca llegan a tocarse.
    filt = _HandSlot()._image_filter
    closest = []
    for clap in range(6):
        for k in range(14):  # ~2 palmadas por segundo, con 4 frames de contacto.
            away = max(0.0, abs(k - 7) - 1.5) / 5.5
            value = np.full(filt.shape, 0.54 + 0.14 * np.sin(0.5 * np.pi * away), dtype=np.float32)
            x = float(filt(value, (clap * 14 + k) / FPS)[0, 0])
            if k in (7, 8):
                closest.append(x - 0.54)
    assert max(closest[4:]) < 0.007


def test_fast_continuous_motion_is_not_taken_for_a_jump() -> None:
    axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    smoother = PoseTransitionSmoother()
    speed = 9.0  # rad/s: rápido, pero por debajo del umbral de salto.
    for k in range(10):
        pose = AvatarPose(
            root_translation=np.zeros((3,), dtype=np.float32),
            local_rotations={"leftUpperArm": quat_from_axis_angle(axis, speed * k / FPS)},
            mouth_open=0.0,
            smile=0.0,
            blink_left=0.0,
            blink_right=0.0,
            gaze_xy=(0.0, 0.0),
            left_hand_openness=0.0,
            right_hand_openness=0.0,
            lower_body_blend=0.0,
        )
        q = smoother.update(pose, 1.0 + k / FPS).local_rotations["leftUpperArm"]
    lag_s = (speed * 9 / FPS - 2.0 * np.arctan2(float(q[2]), float(q[3]))) / speed
    assert 0.0 < lag_s < 0.020
