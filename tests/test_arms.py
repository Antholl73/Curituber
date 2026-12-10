"""Pruebas de coherencia de brazos: cruces donde Pose falla pero las manos sí se detectan."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from curituber.core.topology import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.tracking.arm_fusion import ArmFusion
from curituber.tracking.arm_slot import ArmsOutput
from curituber.tracking.hands import HandsOutput
from curituber.tracking.pipeline import BodyFaceTracker
from curituber.tracking.wrist_guard import PoseWristGuard


ASPECT = 4.0 / 3.0
FPS = 30.0
# Metros -> imagen: 0.36 m de hombros ocupan 0.36 del ancho; centro de hombros en (0.5, 0.45).
CROSSED = {"left": (-0.12, 0.20), "right": (0.12, 0.24)}
OPEN = {"left": (0.30, 0.22), "right": (-0.30, 0.22)}


def _to_image(x: float, y: float) -> tuple[float, float]:
    return 0.5 + x, 0.45 + y * ASPECT


def _pose(wrists: dict[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(world, image, visibility) de una persona de frente con las muñecas dadas en metros."""
    points = {
        LEFT_SHOULDER: (0.18, 0.0, 0.0),
        RIGHT_SHOULDER: (-0.18, 0.0, 0.0),
        LEFT_HIP: (0.10, 0.45, 0.0),
        RIGHT_HIP: (-0.10, 0.45, 0.0),
        LEFT_ELBOW: (0.16, 0.24, -0.12),
        RIGHT_ELBOW: (-0.16, 0.24, -0.12),
        LEFT_WRIST: (*wrists["left"], -0.25),
        RIGHT_WRIST: (*wrists["right"], -0.25),
    }
    world = np.zeros((33, 3), dtype=np.float32)
    image = np.zeros((33, 2), dtype=np.float32)
    for idx, (x, y, z) in points.items():
        world[idx] = (x, y, z)
        image[idx] = _to_image(x, y)
    return world, image, np.full((33,), 0.9, dtype=np.float32)


def _hands(
    wrists: dict[str, tuple[float, float]] | None, sides: tuple[str, ...] = ("left", "right")
) -> HandsOutput:
    """Manos vistas en este frame en las posiciones dadas (metros)."""
    images = {}
    for side in ("left", "right"):
        pos = wrists[side] if wrists is not None else (0.0, 0.0)
        images[side] = np.tile(np.array(_to_image(*pos), dtype=np.float32), (21, 1))
    left = wrists is not None and "left" in sides
    right = wrists is not None and "right" in sides
    empty = np.zeros((21, 3), dtype=np.float32)
    return HandsOutput(
        left, right, empty, images["left"], empty, images["right"], 1.0, 1.0, left, right
    )


class _Runner:
    """Avanza ArmFusion varios frames con el reloj consistente."""

    def __init__(self) -> None:
        self.fusion = ArmFusion()
        self.ts = 1.0

    def run(
        self, pose: tuple[np.ndarray, np.ndarray, np.ndarray], hands: HandsOutput, frames: int = 15
    ) -> ArmsOutput:
        out = None
        for _ in range(frames):
            self.ts += 1.0 / FPS
            out = self.fusion.update(self.ts, True, *pose, hands, ASPECT)
        assert out is not None
        return out


def _is_crossed(out: ArmsOutput) -> bool:
    image_crossed = out.image[LEFT_WRIST, 0] < out.image[RIGHT_WRIST, 0] - 0.05
    world_crossed = out.world[LEFT_WRIST, 0] < out.world[RIGHT_WRIST, 0] - 0.05
    assert image_crossed == world_crossed, "imagen y 3D deben contar lo mismo"
    return bool(image_crossed)


def _swapped(wrists: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    return {"left": wrists["right"], "right": wrists["left"]}


@pytest.mark.parametrize(
    "pose_wrists",
    [
        _swapped(CROSSED),  # Pose le asigna a cada brazo la mano del otro
        {"left": (0.02, 0.20), "right": (-0.02, 0.24)},  # Pose no pasa del centro
    ],
)
def test_arms_cross_when_only_hands_detect_it(pose_wrists: dict) -> None:
    world, image, vis = _pose(pose_wrists)
    world_in, image_in, vis_in = world.copy(), image.copy(), vis.copy()

    out = _Runner().run((world, image, vis), _hands(CROSSED))

    assert _is_crossed(out)
    for side, sh, el, wr in (
        ("left", LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        ("right", RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    ):
        assert np.allclose(out.image[wr], _to_image(*CROSSED[side]), atol=0.01)
        assert 0.15 <= np.linalg.norm(out.world[wr] - out.world[el]) <= 0.32
        assert 0.15 <= np.linalg.norm(out.world[el] - out.world[sh]) <= 0.36
        assert out.world[wr, 2] < -0.10  # Delante del pecho

    # La Pose de entrada sigue intacta: el tracker de manos la usa como evidencia independiente.
    assert np.array_equal(world, world_in)
    assert np.array_equal(image, image_in)
    assert np.array_equal(vis, vis_in)


def test_correct_pose_is_left_untouched() -> None:
    for wrists in (OPEN, CROSSED):
        world, image, vis = _pose(wrists)
        out = _Runner().run((world, image, vis), _hands(wrists))
        assert np.allclose(out.world, world, atol=1e-3)
        assert np.allclose(out.image, image, atol=1e-3)


def test_one_visible_hand_reveals_swap_of_both_arms() -> None:
    out = _Runner().run(_pose(_swapped(CROSSED)), _hands(CROSSED, sides=("left",)))
    assert _is_crossed(out)
    assert np.allclose(out.image[RIGHT_WRIST], _to_image(*CROSSED["right"]), atol=0.01)


def test_swapped_elbows_return_to_their_shoulder() -> None:
    world, image, vis = _pose(_swapped(CROSSED))
    for arr in (world, image):
        arr[[LEFT_ELBOW, RIGHT_ELBOW]] = arr[[RIGHT_ELBOW, LEFT_ELBOW]]
    out = _Runner().run((world, image, vis), _hands(CROSSED))
    assert _is_crossed(out)
    assert out.world[LEFT_ELBOW, 0] > 0.05 > -0.05 > out.world[RIGHT_ELBOW, 0]


def test_hidden_arm_becomes_visible_when_its_hand_is_seen() -> None:
    world, image, vis = _pose(CROSSED)
    vis[[RIGHT_ELBOW, RIGHT_WRIST]] = 0.1
    out = _Runner().run((world, image, vis), _hands(CROSSED))
    assert min(out.visibility[RIGHT_ELBOW], out.visibility[RIGHT_WRIST]) >= 0.35


@pytest.mark.parametrize(
    "pose_wrists", [_swapped(CROSSED), {"left": (0.02, 0.20), "right": (-0.02, 0.24)}]
)
def test_crossing_survives_hidden_hands_until_pose_moves(pose_wrists: dict) -> None:
    runner = _Runner()
    stuck = _pose(pose_wrists)
    assert _is_crossed(runner.run(stuck, _hands(CROSSED)))

    # Brazos cruzados con las manos tapadas: Pose sigue quieto y equivocado.
    assert _is_crossed(runner.run(stuck, _hands(None), frames=45))

    # Al abrir los brazos Pose se mueve: se suelta la corrección aunque no se vean las manos.
    opened = _pose(OPEN)
    out = runner.run(opened, _hands(None), frames=45)
    assert not _is_crossed(out)
    assert np.allclose(out.image[LEFT_WRIST], opened[1][LEFT_WRIST], atol=0.02)


def test_losing_a_hand_does_not_hold_back_a_correct_pose() -> None:
    runner = _Runner()
    runner.run(_pose(OPEN), _hands(OPEN))
    crossed = _pose(CROSSED)
    out = runner.run(crossed, _hands(None), frames=6)
    assert np.allclose(out.image[LEFT_WRIST], crossed[1][LEFT_WRIST], atol=0.01)


def test_unreachable_hand_is_ignored() -> None:
    pose = _pose(OPEN)
    far = {"left": (-0.48, -0.30), "right": OPEN["right"]}
    out = _Runner().run(pose, _hands(far))
    assert np.allclose(out.image[LEFT_WRIST], pose[1][LEFT_WRIST], atol=1e-3)


def test_wrist_guard_lets_real_crossings_through() -> None:
    # Cruce real: sin predecir la velocidad, el salto entre frames parece un intercambio.
    cases = [(s, phase) for s in (0.2, 0.25, 0.3, 0.5) for phase in np.linspace(0.0, 0.9, 10)]
    for seconds, phase in cases:
        guard = PoseWristGuard()
        for k in range(45):
            t = float(np.clip(((k + phase) / FPS - 0.4) / seconds, 0.0, 1.0))
            mix = 0.5 - 0.5 * np.cos(np.pi * t)
            wrists = {
                side: tuple((1.0 - mix) * np.array(OPEN[side]) + mix * np.array(CROSSED[side]))
                for side in ("left", "right")
            }
            world, image, vis = _pose(wrists)
            assert guard.apply(image, world, vis, 1.0 + k / FPS) is False


def test_wrist_guard_undoes_brief_swap_but_accepts_a_lasting_one() -> None:
    guard = PoseWristGuard()
    ts = 1.0
    for _ in range(5):
        ts += 1.0 / FPS
        world, image, vis = _pose(CROSSED)
        assert guard.apply(image, world, vis, ts) is False

    for frame in range(guard.CONFIRM_FRAMES + 1):
        ts += 1.0 / FPS
        world, image, vis = _pose(_swapped(CROSSED))
        undone = guard.apply(image, world, vis, ts)
        assert undone is (frame < guard.CONFIRM_FRAMES)
        expected = CROSSED if undone else _swapped(CROSSED)
        assert np.allclose(image[LEFT_WRIST], _to_image(*expected["left"]), atol=1e-4)
        assert np.allclose(world[LEFT_WRIST, :2], expected["left"], atol=1e-4)


def test_pipeline_reports_crossed_arms_when_pose_model_does_not() -> None:
    def _landmarks(rows: np.ndarray, vis: float = 0.9) -> list:
        return [
            SimpleNamespace(
                x=float(r[0]), y=float(r[1]), z=float(r[2]) if len(r) > 2 else 0.0, visibility=vis
            )
            for r in rows
        ]

    def _pose_result(wrists: dict) -> SimpleNamespace:
        world, image, _ = _pose(wrists)
        return SimpleNamespace(
            pose_landmarks=[_landmarks(image)], pose_world_landmarks=[_landmarks(world)]
        )

    def _hand_result(wrists: dict) -> SimpleNamespace:
        hands = [np.tile(np.array(_to_image(*wrists[s])), (21, 1)) for s in ("left", "right")]
        for hand in hands:
            hand[9] += (0.0, -0.08)
        return SimpleNamespace(
            hand_landmarks=[_landmarks(h) for h in hands],
            hand_world_landmarks=[_landmarks(h) for h in hands],
            handedness=[
                [SimpleNamespace(category_name=name, score=0.97)] for name in ("Left", "Right")
            ],
        )

    def _mix(a: dict, b: dict, t: float) -> dict:
        return {s: tuple((1.0 - t) * np.array(a[s]) + t * np.array(b[s])) for s in a}

    with BodyFaceTracker(
        pose_variant="lite", enable_face=False, hands_mode="always", auto_download=False
    ) as tracker:
        assert tracker._hand_tracker is not None
        real_pose = tracker._pose_detector
        tracker._pose_detector = SimpleNamespace(
            detect_for_video=lambda *_: _pose_result(pose_wrists), close=real_pose.close
        )
        tracker._hand_tracker.infer_raw = lambda *_: _hand_result(hand_wrists)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        for k in range(45):  # Brazos abiertos, cruce de 0.5 s y cruce sostenido.
            cross = float(np.clip((k - 10) / 15.0, 0.0, 1.0))
            hand_wrists = _mix(OPEN, CROSSED, cross)
            # Al taparse, Pose deja las muñecas cada una en su lado.
            pose_wrists = hand_wrists if cross < 0.6 else _swapped(hand_wrists)
            frame = tracker.process_rgb(rgb, timestamp_s=1.0 + k / FPS)

        assert frame.pose_image[LEFT_WRIST, 0] < frame.pose_image[RIGHT_WRIST, 0] - 0.05
        assert frame.pose_world[LEFT_WRIST, 0] < frame.pose_world[RIGHT_WRIST, 0] - 0.05
        # Cada brazo termina en su propia mano.
        assert np.allclose(frame.pose_image[LEFT_WRIST], frame.left_hand_image[0], atol=0.02)
        assert np.allclose(frame.pose_image[RIGHT_WRIST], frame.right_hand_image[0], atol=0.02)
