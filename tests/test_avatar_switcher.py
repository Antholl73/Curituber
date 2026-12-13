"""Pruebas para cambio de avatar en vivo bajo demanda y liberación previa de memoria."""

from __future__ import annotations

import os
from pathlib import Path
import weakref

import numpy as np
import pytest

import curituber.app.avatar_switcher as switcher
from curituber.app.avatar_switcher import (
    AvatarRoster,
    consume_live_switch,
    request_live_switch,
    swap_avatar_renderer,
)
from curituber.app.cli import main as cli_main
from curituber.assets.mannequin import build_mannequin_glb
from curituber.core.math3d import quat_identity
from curituber.core.types import AvatarPose
from curituber.render.avatar_scene import SkinnedAvatarRenderer
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.skeleton import CANONICAL_BONES
from curituber.retarget.solver import HumanoidRetargeter


def test_avatar_roster_orders_slots_and_resolves_targets(tmp_path: Path) -> None:
    avatars_dir = tmp_path / "avatars"
    avatars_dir.mkdir(parents=True)
    older = avatars_dir / "hero_one_111111111111.glb"
    newer = avatars_dir / "hero_two_222222222222.glb"
    build_mannequin_glb(older)
    build_mannequin_glb(newer)
    os.utime(older, (1000.0, 1000.0))
    os.utime(newer, (2000.0, 2000.0))

    roster = AvatarRoster(newer, cache_dir=tmp_path)
    assert len(roster.slots) == 3
    assert roster.slots[0].is_mannequin
    assert roster.slots[1].label == "hero_two"
    assert roster.slots[2].label == "hero_one"
    assert roster.current_index() == 1

    assert roster.resolve_target("2") == roster.slots[2]
    assert roster.resolve_target("0") == roster.slots[0]
    assert roster.resolve_target("mannequin") == roster.slots[0]
    assert roster.resolve_target("next") == roster.slots[2]
    assert roster.resolve_target("prev") == roster.slots[0]
    assert roster.resolve_target("hero_one") == roster.slots[2]
    assert roster.resolve_target("inexistente_xyz") is None

    # Ruta personalizada fuera de cache/avatars se conserva como slot extra
    custom = tmp_path / "custom_avatar.glb"
    build_mannequin_glb(custom)
    roster_custom = AvatarRoster(custom, cache_dir=tmp_path)
    assert len(roster_custom.slots) == 4
    assert roster_custom.current_index() == 3
    assert roster_custom.resolve_target(str(custom)) == roster_custom.slots[3]


def test_live_switch_command_roundtrip_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CURITUBER_CACHE_DIR", str(tmp_path))
    assert consume_live_switch(tmp_path) is None

    rc = cli_main(["switch", "2"])
    assert rc == 0
    assert consume_live_switch(tmp_path) == "2"
    assert consume_live_switch(tmp_path) is None

    request_live_switch("next", cache_dir=tmp_path)
    assert consume_live_switch(tmp_path) == "next"
    assert consume_live_switch(tmp_path) is None


def test_swap_releases_previous_asset_before_loading_next(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_glb = tmp_path / "first.glb"
    second_glb = tmp_path / "second.glb"
    build_mannequin_glb(first_glb)
    build_mannequin_glb(second_glb)

    first_asset = load_glb_avatar(first_glb)
    prev_asset_ref = weakref.ref(first_asset)

    class _FakeRenderer:
        def __init__(self, asset: object) -> None:
            self.asset = asset
            self.released = False

        def release(self) -> None:
            self.released = True
            self.asset = None

    fake_renderer = _FakeRenderer(first_asset)
    del first_asset

    retargeter = HumanoidRetargeter()
    retargeter._neutral_hip_y = 0.55

    prev_dead_before_load = False

    def _spied_load(path: Path) -> object:
        nonlocal prev_dead_before_load
        prev_dead_before_load = prev_asset_ref() is None and fake_renderer.released
        return load_glb_avatar(path)

    monkeypatch.setattr(switcher, "load_glb_avatar", _spied_load)
    monkeypatch.setattr(
        retargeter,
        "set_rest_dirs",
        retargeter.set_rest_dirs,
    )

    next_renderer, verts = swap_avatar_renderer(
        None,
        second_glb,
        retargeter,
        fake_renderer,  # type: ignore[arg-type]
    )
    assert prev_dead_before_load is True
    assert next_renderer is None
    assert verts > 0
    # Preserva calibración / memoria de pose del retargeter entre avatares
    assert retargeter._neutral_hip_y == pytest.approx(0.55)
    assert "leftThumb" in retargeter._rest_dirs
    assert isinstance(retargeter._rest_dirs["leftThumb"], np.ndarray)


def test_swap_avatar_renderer_headless_egl_renders_after_swap(tmp_path: Path) -> None:
    import moderngl

    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception:  # noqa: BLE001 - sin contexto EGL la prueba se omite
        pytest.skip("Contexto EGL headless no disponible en este entorno")

    glb_a = tmp_path / "a.glb"
    glb_b = tmp_path / "b.glb"
    build_mannequin_glb(glb_a)
    build_mannequin_glb(glb_b)

    retargeter = HumanoidRetargeter()
    fbo = ctx.simple_framebuffer((160, 120), components=4)
    renderer: SkinnedAvatarRenderer | None = None
    try:
        renderer, _ = swap_avatar_renderer(ctx, glb_a, retargeter, None)
        assert isinstance(renderer, SkinnedAvatarRenderer)
        assert renderer._asset is not None
        ref_a = weakref.ref(renderer._asset)

        renderer, _ = swap_avatar_renderer(ctx, glb_b, retargeter, renderer)
        assert isinstance(renderer, SkinnedAvatarRenderer)
        assert ref_a() is None

        fbo.use()
        ctx.clear(0.0, 0.0, 0.0, 0.0)
        pose = AvatarPose(
            root_translation=np.zeros((3,), dtype=np.float32),
            local_rotations={name: quat_identity() for name in CANONICAL_BONES},
            mouth_open=0.0,
            smile=0.0,
            blink_left=0.0,
            blink_right=0.0,
            gaze_xy=(0.0, 0.0),
            left_hand_openness=1.0,
            right_hand_openness=1.0,
            lower_body_blend=1.0,
        )
        renderer.render(pose, 160.0 / 120.0)
        rgba = np.frombuffer(fbo.read(components=4), dtype=np.uint8).reshape(120, 160, 4)
        assert int(np.count_nonzero(rgba[:, :, 3] > 200)) > 500
    finally:
        if renderer is not None:
            renderer.release()
        fbo.release()
        ctx.release()
