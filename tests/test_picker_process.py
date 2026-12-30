"""Selector de personajes en subproceso: devuelve lo mismo que dentro del menú y no deja ONNX aquí."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import types

import pytest

from curituber.app import picker_process
from curituber.app.picker_process import PickerError
from curituber.app.video_picker_model import AvatarOption
from curituber.core.tasks import TaskCancelled, WorkerFailed
from curituber.video.contracts import PointPrompt, Shot, TargetSpec

_SHOTS = [Shot(0, 0, 48), Shot(1, 48, 131)]
_AVATARS = [
    AvatarOption("maniquí", Path("/tmp/cache/mannequin_v3.glb")),
    AvatarOption("Doom ñ", Path("/tmp/cache/avatars/curi_02 Doom.glb")),
]
# Decimales sin redondear: tienen que volver exactos (JSON guarda todos los dígitos).
_TARGETS = [
    TargetSpec(
        0,
        0,
        Path("/tmp/cache/avatars/curi_02 Doom.glb"),
        "head",
        (PointPrompt(0.1 + 0.2, 1 / 3, True), PointPrompt(0.987654321012345, 2e-17, False)),
        7,
    ),
    TargetSpec(1, 1, Path("/tmp/cache/mannequin_v3.glb"), "body", (), None),
]


def _kwargs(**over: object) -> dict[str, object]:
    kw: dict[str, object] = {
        "default_mode": "head",
        "initial_targets": _TARGETS,
        "models_dir": Path("/tmp/models"),
        "prefer_gpu": False,
    }
    kw.update(over)
    return kw


@pytest.mark.parametrize(
    "over", [{}, {"initial_targets": None, "models_dir": None, "default_mode": "body"}]
)
def test_request_round_trip_is_exact(over: dict[str, object]) -> None:
    kw = _kwargs(**over)
    data = picker_process.encode_request(Path("clip con espacio.mp4"), _SHOTS, _AVATARS, **kw)  # type: ignore[arg-type]
    decoded = picker_process.decode_request(data)
    assert decoded == {
        "video_path": Path("clip con espacio.mp4"),
        "shots": _SHOTS,
        "avatars": _AVATARS,
        **kw,
    }


@pytest.mark.parametrize("targets", [_TARGETS, None, []])
def test_result_round_trip_is_exact(targets: list[TargetSpec] | None) -> None:
    assert picker_process.decode_result(picker_process.encode_result(targets)) == targets


def _run_child_in_process(monkeypatch: pytest.MonkeyPatch, fake_pick: object) -> list[list[str]]:
    """`run_worker_process` ejecuta aquí mismo el lado del subproceso con un selector falso."""
    calls: list[list[str]] = []
    fake_module = types.ModuleType("curituber.app.video_picker")
    fake_module.pick_video_targets = fake_pick  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "curituber.app.video_picker", fake_module)
    monkeypatch.setattr(picker_process, "ensure_models", lambda **_k: {})

    def fake_run(cmd: list[str], **_k: object) -> str:
        calls.append(cmd)
        assert cmd[:3] == [sys.executable, "-m", "curituber.app.picker_process"]
        assert picker_process.main(cmd[3:]) == 0
        return ""

    monkeypatch.setattr(picker_process, "run_worker_process", fake_run)
    return calls


def test_subprocess_gets_the_same_arguments_and_returns_its_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def fake_pick(video_path: Path, shots: list[Shot], avatars: list[AvatarOption], **kw: object):
        seen.update(video_path=video_path, shots=shots, avatars=avatars, **kw)
        return _TARGETS

    calls = _run_child_in_process(monkeypatch, fake_pick)
    picked = picker_process.pick_video_targets(Path("clip.mp4"), _SHOTS, _AVATARS, **_kwargs())  # type: ignore[arg-type]
    assert len(calls) == 1
    assert picked == _TARGETS
    assert seen == {
        "video_path": Path("clip.mp4"),
        "shots": _SHOTS,
        "avatars": _AVATARS,
        **_kwargs(),
    }


def test_cancelled_selection_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _run_child_in_process(monkeypatch, lambda *_a, **_k: None)
    assert picker_process.pick_video_targets(Path("clip.mp4"), _SHOTS, _AVATARS) is None


def test_ctrl_c_still_arrives_as_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(picker_process, "ensure_models", lambda **_k: {})

    def ctrl_c(*_a: object, **_k: object) -> str:
        raise TaskCancelled("Selección cancelada (Ctrl+C).")

    monkeypatch.setattr(picker_process, "run_worker_process", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        picker_process.pick_video_targets(Path("clip.mp4"), _SHOTS, _AVATARS)


def test_failure_keeps_the_subprocess_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(picker_process, "ensure_models", lambda **_k: {})

    def fails(*_a: object, **_k: object) -> str:
        raise WorkerFailed("GLFWError: no display", "Traceback...\nGLFWError: no display", 1)

    monkeypatch.setattr(picker_process, "run_worker_process", fails)
    with pytest.raises(PickerError) as info:
        picker_process.pick_video_targets(Path("clip.mp4"), _SHOTS, _AVATARS)
    assert "GLFWError: no display" in str(info.value)
    assert info.value.details.endswith("GLFWError: no display")  # Lo que lee `friendly_errors`


def test_launcher_does_not_load_onnx_or_glfw() -> None:
    # Importarlo desde el menú no debe traer SAM 2.1 ni ONNX Runtime: esa es su razón de ser.
    code = (
        "import sys, curituber.app.picker_process\n"
        "print(sorted(m for m in ('onnxruntime', 'glfw', 'curituber.app.video_picker',"
        " 'curituber.video.segmentation') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    assert out.stdout.strip() == "[]"
