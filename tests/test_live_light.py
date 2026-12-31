"""Modo en vivo ligero: cierre seguro, render único, gráfica integrada y kernel sin reiniciar."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Self

import numpy as np
import pytest

from curituber.assets.mannequin import build_mannequin_glb
from curituber.core.math3d import quat_identity
from curituber.core.types import AvatarPose
from curituber.output.v4l2 import V4L2LoopbackStatus, kernel_modules_missing, kernel_reboot_hint
from curituber.output.virtual_cam import VCAM_BG_COLORS, OffscreenFrameReader, VirtualCamConfig
from curituber.render.avatar_layer import fit_viewport
from curituber.render.gl_device import pick_primary_device
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.skeleton import CANONICAL_BONES


def _rest_pose() -> AvatarPose:
    return AvatarPose(
        root_translation=np.zeros((3,), dtype=np.float32),
        local_rotations={b: quat_identity() for b in CANONICAL_BONES},
        mouth_open=0.3,
        smile=0.2,
        blink_left=0.0,
        blink_right=0.0,
        gaze_xy=(0.0, 0.0),
        left_hand_openness=1.0,
        right_hand_openness=1.0,
        lower_body_blend=0.4,
    )


# --- Kernel actualizado sin reiniciar -------------------------------------------------------


def test_kernel_modules_missing_only_when_running_kernel_has_no_folder(tmp_path: Path) -> None:
    root = tmp_path / "modules"
    (root / "7.4.0-6-cachyos").mkdir(parents=True)
    assert kernel_modules_missing(release="7.4.0-3-cachyos", module_roots=(root,)) is True
    assert kernel_modules_missing(release="7.4.0-6-cachyos", module_roots=(root,)) is False
    # Sin carpeta de módulos (otro sistema) no se puede saber: no se avisa
    assert kernel_modules_missing(release="x", module_roots=(tmp_path / "nada",)) is False
    hint = kernel_reboot_hint("7.4.0-3-cachyos")
    assert "Reinicia" in hint and "7.4.0-3-cachyos" in hint and "modprobe v4l2loopback" in hint


def test_virtual_cam_and_guide_ask_to_reboot_after_kernel_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from curituber.output import platform_setup as ps_mod
    from curituber.output import virtual_cam as vcam_mod
    from curituber.output.platform_setup import PlatformInfo, build_streaming_guide

    no_device = V4L2LoopbackStatus(module_loaded=False, devices=(), recommended_device=None)
    monkeypatch.setattr(vcam_mod.sys, "platform", "linux")
    monkeypatch.setattr(vcam_mod, "detect_v4l2loopback", lambda: no_device)
    monkeypatch.setattr(vcam_mod, "kernel_modules_missing", lambda: True)
    with pytest.raises(RuntimeError, match="Reinicia el equipo"):
        vcam_mod.VirtualCamSink(VirtualCamConfig(device=None)).open()

    monkeypatch.setattr(ps_mod, "detect_v4l2loopback", lambda: no_device)
    monkeypatch.setattr(ps_mod, "kernel_modules_missing", lambda: True)
    info = PlatformInfo(os_key="linux", os_label="Linux", distro_family="arch", desktop="niri")
    guide = build_streaming_guide("linux", platform_info=info)
    assert guide.ready is False
    assert any("Reinicia el equipo" in ln for ln in guide.status_lines)
    assert any("modprobe v4l2loopback" in ln for ln in guide.status_lines)


# --- Gráfica principal para el render sin ventana -------------------------------------------


def test_pick_primary_device_prefers_the_gpu_that_drives_the_screen(tmp_path: Path) -> None:
    for card, boot_vga in (("card0", "0"), ("card1", "1")):
        dev = tmp_path / card / "device"
        dev.mkdir(parents=True)
        (dev / "boot_vga").write_text(f"{boot_vga}\n", encoding="ascii")
    # Orden de EGL en un portátil NVIDIA + Intel: NVIDIA (x2), Intel, software
    nodes = ["/dev/dri/card0", "/dev/dri/card0", "/dev/dri/card1", None]
    assert pick_primary_device(nodes, sys_drm_dir=tmp_path) == 2
    # Sin marca de gráfica principal se deja el orden de siempre
    assert pick_primary_device(["/dev/dri/card7", None], sys_drm_dir=tmp_path) is None
    assert pick_primary_device([], sys_drm_dir=tmp_path) is None


# --- Render único: la capa del avatar ------------------------------------------------------


def test_fit_viewport_keeps_the_layer_proportion_centered() -> None:
    assert fit_viewport(960, 720, 960, 720) == (0, 0, 960, 720)
    assert fit_viewport(1600, 900, 960, 720) == (200, 0, 1200, 900)
    assert fit_viewport(960, 1000, 960, 720) == (0, 140, 960, 720)


def _egl_context():
    from curituber.render.gl_device import create_headless_context

    try:
        return create_headless_context()
    except Exception:  # noqa: BLE001 - sin contexto EGL la prueba se omite
        pytest.skip("Contexto EGL no disponible para render offscreen")


def test_avatar_layer_copies_exactly_what_the_double_render_drew(tmp_path: Path) -> None:
    from curituber.render.avatar_layer import AvatarLayer
    from curituber.render.avatar_scene import SkinnedAvatarRenderer

    ctx = _egl_context()
    glb = tmp_path / "mannequin.glb"
    build_mannequin_glb(glb)
    renderer = SkinnedAvatarRenderer(ctx, load_glb_avatar(glb))
    w, h = 320, 240
    reader = OffscreenFrameReader(ctx, w, h)
    layer = AvatarLayer(ctx, w, h)
    window = ctx.simple_framebuffer((w, h), components=4)
    pose = _rest_pose()
    try:
        for mode in ("auto", "stream", "full"):
            layer.begin()
            renderer.render(pose, aspect=layer.aspect, camera_mode=mode)
            # Cámara virtual: todos los fondos (el azul redondea 229.5) y filas de arriba abajo
            for bg in VCAM_BG_COLORS.values():
                reader.begin(bg)
                renderer.render(pose, aspect=w / h, camera_mode=mode)
                before = reader.read_rgb().copy()
                reader.begin(bg)
                layer.composite((0, 0, w, h), bg, flip=True)
                assert np.array_equal(reader.read_rgb_top_down(), before)
            # Ventana con fondo transparente: también el alfa
            transparent = (0.0, 0.0, 0.0, 0.0)
            window.use()
            ctx.viewport = (0, 0, w, h)
            ctx.clear(*transparent)
            renderer.render(pose, aspect=w / h, camera_mode=mode)
            before_rgba = window.read(components=4, alignment=1)
            ctx.clear(*transparent)
            layer.composite(fit_viewport(w, h, w, h), transparent)
            after_rgba = window.read(components=4, alignment=1)
            assert after_rgba == before_rgba
            assert max(after_rgba[3::4]) == 255  # El avatar está dibujado (no todo transparente)
    finally:
        window.release()
        layer.release()
        reader.release()
        renderer.release()
        ctx.release()


# --- Ventana: un intento fallido no rompe el siguiente ---------------------------------------


def test_new_window_works_while_an_old_window_and_context_are_still_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    glfw = pytest.importorskip("glfw")
    import moderngl

    from curituber.render.window import GlfwWindow

    create = glfw.create_window

    def _hidden(*args: object, **kwargs: object) -> object:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        return create(*args, **kwargs)

    monkeypatch.setattr(glfw, "create_window", _hidden)
    try:
        leftover = GlfwWindow(64, 48, title="sin cerrar")  # Como tras un fallo al arrancar
    except Exception:  # noqa: BLE001 - sin sesión gráfica la prueba se omite
        pytest.skip("Sin sesión gráfica para abrir ventanas GLFW")
    other = moderngl.create_standalone_context(backend="egl")
    try:
        window = GlfwWindow(64, 48, title="segundo intento")
        fb_w, fb_h = window.begin_frame((0.2, 0.4, 0.6, 1.0))
        assert (fb_w, fb_h) == window.framebuffer_size()
        assert window.ctx.screen.read(components=4)[:4] == bytes((51, 102, 153, 255))
        window.close()  # `glfw.terminate` cierra también la ventana sobrante
    finally:
        other.release()
    assert leftover.ctx is not window.ctx


def test_live_loop_closes_the_window_when_the_virtual_camera_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curituber.app import avatar_runner as ar

    closed: list[str] = []

    class _Closable:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            closed.append(self.name)

    class _Cam(_Closable):
        actual_width, actual_height = 640, 480

    class _Window:
        ctx = object()

        def __init__(self, *_: object, **__: object) -> None: ...

        def close(self) -> None:
            closed.append("window")

    class _Renderer:
        def release(self) -> None:
            closed.append("renderer")

    class _Quad:
        def __init__(self, *_: object) -> None: ...

        def release(self) -> None:
            closed.append("pip")

    class _BrokenSink:
        def __init__(self, *_: object, **__: object) -> None: ...

        def open(self) -> str:
            raise RuntimeError("No se encontró ninguna cámara virtual v4l2loopback activa.")

    monkeypatch.setattr(ar, "WebcamCapture", lambda _cfg: _Cam("camera"))
    monkeypatch.setattr(ar, "BodyFaceTracker", lambda **_kw: _Closable("tracker"))
    monkeypatch.setattr(ar, "GlfwWindow", _Window)
    monkeypatch.setattr(ar, "TexturedQuadRenderer", _Quad)
    monkeypatch.setattr(ar, "swap_avatar_renderer", lambda *_a: (_Renderer(), 0))
    monkeypatch.setattr(ar, "consume_live_switch", lambda: None)
    monkeypatch.setattr(ar, "AvatarRoster", lambda _p: SimpleNamespace())
    monkeypatch.setattr(ar, "VirtualCamSink", _BrokenSink)

    with pytest.raises(RuntimeError, match="v4l2loopback"):
        ar.run_avatar_loop(glb_path=tmp_path / "a.glb", enable_mic=False, virtual_cam=True)
    # Todo lo abierto se cerró, la ventana incluida (antes quedaba abierta)
    assert closed == ["renderer", "pip", "window", "tracker", "camera"]


# --- Sin nadie delante: búsqueda espaciada ---------------------------------------------------


def test_tracker_searches_one_frame_in_three_when_nobody_is_in_front() -> None:
    from curituber.tracking.pipeline import BodyFaceTracker

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    with BodyFaceTracker(enable_face=True, hands_mode="auto", auto_download=False) as tracker:
        calls: list[int] = []
        real = tracker._pose_detector

        class _Counting:
            def detect_for_video(self, image: object, ts_ms: int) -> object:
                calls.append(ts_ms)
                return real.detect_for_video(image, ts_ms)

            def close(self) -> None:
                real.close()

        tracker._pose_detector = _Counting()  # type: ignore[assignment]
        mouths = []
        for i in range(150):  # 5 s a 30 FPS
            res = tracker.process_rgb(frame, timestamp_s=1.0 + i / 30.0, mic_mouth_open=0.5)
            assert res.pose_detected is False and res.face_detected is False
            mouths.append(res.mouth_open_effective)
        # Los 2 primeros segundos en cada frame; después, 1 de cada 3
        first_2s = [ts for ts in calls if ts < 3000]
        assert len(first_2s) >= 60
        assert len(calls) - len(first_2s) == pytest.approx(90 / 3, abs=2)
        # La boca sigue al micrófono en todos los frames, también en los saltados
        assert all(m == pytest.approx(0.5, abs=1e-4) for m in mouths)

        # En cuanto vuelve a verse a alguien, se busca otra vez en cada frame
        seen = SimpleNamespace(pose_landmarks=[object()])
        tracker._note_search(seen, None, None, 6.0)  # type: ignore[arg-type]
        assert tracker._search_due(6.0) is True
        assert tracker._search_due(9.0) is True
