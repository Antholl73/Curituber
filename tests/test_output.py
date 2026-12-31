"""Pruebas unitarias del Hito 5: detección v4l2loopback, cámara virtual y FBO sin copias extra."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

from curituber.app.cli import main as cli_main
from curituber.assets.mannequin import build_mannequin_glb
from curituber.core.math3d import quat_identity
from curituber.core.types import AvatarPose
from curituber.output.v4l2 import (
    NIRI_OBS_KDL_SNIPPET,
    V4L2_MODPROBE_CMD,
    detect_v4l2loopback,
)
from curituber.output.virtual_cam import (
    VCAM_BG_COLORS,
    OffscreenFrameReader,
    VirtualCamConfig,
    VirtualCamSink,
)
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.skeleton import CANONICAL_BONES


def test_detect_v4l2loopback_ignores_physical_cams_and_prioritizes_curituber(
    tmp_path: Path,
) -> None:
    sys_video = tmp_path / "sys_video"
    sys_mod = tmp_path / "v4l2loopback"
    dev_dir = tmp_path / "dev"
    sys_video.mkdir()
    dev_dir.mkdir()

    # Sin módulo ni dispositivos virtuales
    empty = detect_v4l2loopback(sys_video_dir=sys_video, sys_module_dir=sys_mod, dev_dir=dev_dir)
    assert empty.module_loaded is False
    assert empty.ready is False
    assert empty.recommended_device is None
    assert "v4l2loopback" in empty.modprobe_command

    # Cámara física USB (driver uvcvideo): debe ignorarse
    phys = sys_video / "video0"
    (phys / "device").mkdir(parents=True)
    uvc_drv = tmp_path / "uvcvideo"
    uvc_drv.mkdir()
    (phys / "device" / "driver").symlink_to(uvc_drv)
    (phys / "name").write_text("Integrated Webcam\n", encoding="utf-8")
    (dev_dir / "video0").write_text("", encoding="utf-8")

    # Dos dispositivos virtuales: uno genérico y otro llamado "Curituber"
    sys_mod.mkdir()
    v1 = sys_video / "video8"
    v1.mkdir()
    (v1 / "name").write_text("OBS Virtual Camera\n", encoding="utf-8")
    (dev_dir / "video8").write_text("", encoding="utf-8")

    v2 = sys_video / "video10"
    v2.mkdir()
    (v2 / "name").write_text("Curituber\n", encoding="utf-8")
    (dev_dir / "video10").write_text("", encoding="utf-8")

    st = detect_v4l2loopback(sys_video_dir=sys_video, sys_module_dir=sys_mod, dev_dir=dev_dir)
    assert st.module_loaded is True
    assert st.ready is True
    assert st.recommended_device == str(dev_dir / "video10")
    assert [label for _, label in st.devices] == ["Curituber", "OBS Virtual Camera"]


def test_virtual_cam_sink_sends_frames_and_reports_missing_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[np.ndarray] = []

    class _FakeCam:
        def __init__(self, *, width: int, height: int, fps: int, device: str) -> None:
            self.width, self.height, self.fps, self.device = width, height, fps, device
            self.closed = False

        def send(self, frame: np.ndarray) -> None:
            sent.append(frame.copy())

        def close(self) -> None:
            self.closed = True

    fake_holder: dict[str, _FakeCam] = {}

    def _factory(**kwargs: object) -> _FakeCam:
        cam = _FakeCam(**kwargs)  # type: ignore[arg-type]
        fake_holder["cam"] = cam
        return cam

    cfg = VirtualCamConfig(width=320, height=240, fps=30, device="/dev/video10", bg_mode="green")
    with VirtualCamSink(cfg, camera_factory=_factory) as sink:
        assert sink.device_name == "/dev/video10"
        buf = np.full((240, 320, 3), 120, dtype=np.uint8)
        sink.send_rgb(buf)
        sink.send_rgb(buf)
        assert sink.frames_sent == 2

    assert len(sent) == 2
    assert fake_holder["cam"].closed is True

    # Sin dispositivo virtual disponible debe lanzar error claro con el comando modprobe
    from curituber.output import virtual_cam as vcam_mod
    from curituber.output.v4l2 import V4L2LoopbackStatus

    monkeypatch.setattr(vcam_mod.sys, "platform", "linux")
    monkeypatch.setattr(
        vcam_mod,
        "detect_v4l2loopback",
        lambda: V4L2LoopbackStatus(module_loaded=False, devices=(), recommended_device=None),
    )
    monkeypatch.setattr(vcam_mod, "kernel_modules_missing", lambda: False)
    with pytest.raises(RuntimeError, match="modprobe v4l2loopback"):
        VirtualCamSink(VirtualCamConfig(device=None)).open()

    with pytest.raises(ValueError):
        VirtualCamSink(VirtualCamConfig(bg_mode="magenta"))


def test_offscreen_frame_reader_renders_chroma_and_reuses_buffers(tmp_path: Path) -> None:
    import moderngl

    from curituber.render.avatar_scene import SkinnedAvatarRenderer

    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception:  # noqa: BLE001 - sin contexto EGL la prueba se omite
        pytest.skip("Contexto EGL no disponible para render offscreen")

    glb = tmp_path / "mannequin.glb"
    build_mannequin_glb(glb)
    asset = load_glb_avatar(glb)
    renderer = SkinnedAvatarRenderer(ctx, asset)
    reader = OffscreenFrameReader(ctx, 240, 180)
    pose = AvatarPose(
        root_translation=np.zeros((3,), dtype=np.float32),
        local_rotations={b: quat_identity() for b in CANONICAL_BONES},
        mouth_open=0.0,
        smile=0.0,
        blink_left=0.0,
        blink_right=0.0,
        gaze_xy=(0.0, 0.0),
        left_hand_openness=1.0,
        right_hand_openness=1.0,
        lower_body_blend=1.0,
    )
    try:
        reader.begin(VCAM_BG_COLORS["green"])
        renderer.render(pose, aspect=240.0 / 180.0, camera_mode="full")
        frame1 = reader.read_rgb()
        ptr1 = frame1.__array_interface__["data"][0]

        reader.begin(VCAM_BG_COLORS["green"])
        renderer.render(pose, aspect=240.0 / 180.0, camera_mode="full")
        frame2 = reader.read_rgb()
        ptr2 = frame2.__array_interface__["data"][0]

        # Misma dirección de memoria (0 asignaciones por frame) y chroma verde en las esquinas
        assert ptr1 == ptr2
        assert frame2.shape == (180, 240, 3)
        assert int(frame2[4, 4, 1]) > 200 and int(frame2[4, 4, 0]) < 20
        # El avatar ocupa el centro de la imagen (píxeles distintos del verde chroma)
        non_green = np.abs(frame2.astype(int) - np.array([0, 217, 38])).max(axis=2) > 40
        full_px = int(non_green.sum())
        assert full_px > 800

        # Modo `stream` (abdomen para arriba) acerca la cámara y llena mucho más el encuadre
        reader.begin(VCAM_BG_COLORS["green"])
        renderer.render(pose, aspect=240.0 / 180.0, camera_mode="stream")
        stream_frame = reader.read_rgb()
        stream_non_green = (
            np.abs(stream_frame.astype(int) - np.array([0, 217, 38])).max(axis=2) > 40
        )
        assert int(stream_non_green.sum()) > full_px * 1.4
    finally:
        reader.release()
        renderer.release()
        ctx.release()


def test_stream_setup_cli_and_niri_snippet_stay_lightweight(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(["stream-setup", "--os", "linux"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "v4l2loopback" in out
    assert "curituber" in out
    assert 'match app-id="^curituber$"' in NIRI_OBS_KDL_SNIPPET
    assert "exclusive_caps=1" in V4L2_MODPROBE_CMD

    assert cli_main(["stream-setup", "--os", "windows"]) == 0
    win_out = capsys.readouterr().out
    assert "OBS Virtual Camera" in win_out

    assert cli_main(["stream-setup", "--os", "macos"]) == 0
    mac_out = capsys.readouterr().out
    assert "OBS Virtual Camera" in mac_out
    assert "pyvirtualcam" not in sys.modules


def test_platform_detection_and_cross_platform_virtual_cam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curituber.output import platform_setup as ps_mod
    from curituber.output import virtual_cam as vcam_mod
    from curituber.output.platform_setup import build_streaming_guide, detect_platform
    from curituber.output.v4l2 import V4L2LoopbackStatus

    monkeypatch.setattr(
        ps_mod,
        "detect_v4l2loopback",
        lambda: V4L2LoopbackStatus(module_loaded=False, devices=(), recommended_device=None),
    )
    # Sin depender de si el equipo que corre la prueba tiene un kernel recién actualizado
    monkeypatch.setattr(ps_mod, "kernel_modules_missing", lambda: False)

    # Ubuntu / Debian en Wayland GNOME
    os_rel = tmp_path / "os-release"
    os_rel.write_text('ID=ubuntu\nID_LIKE=debian\nNAME="Ubuntu"\n', encoding="utf-8")
    ub = detect_platform(
        platform_str="linux",
        env={"WAYLAND_DISPLAY": "wayland-0", "XDG_CURRENT_DESKTOP": "ubuntu:GNOME"},
        os_release_path=os_rel,
    )
    assert ub.os_key == "linux"
    assert ub.distro_family == "debian"
    assert ub.desktop == "gnome"
    ub_guide = build_streaming_guide("linux", platform_info=ub)
    assert any("apt install v4l2loopback-dkms" in ln for ln in ub_guide.status_lines)

    # Fedora + Hyprland
    os_rel.write_text('ID=fedora\nNAME="Fedora Linux"\n', encoding="utf-8")
    fed = detect_platform(
        platform_str="linux",
        env={"WAYLAND_DISPLAY": "wayland-1", "HYPRLAND_INSTANCE_SIGNATURE": "abc"},
        os_release_path=os_rel,
    )
    assert fed.distro_family == "fedora"
    assert fed.desktop == "hyprland"
    fed_guide = build_streaming_guide("linux", platform_info=fed)
    assert any("Hyprland" in ln for ln in fed_guide.obs_lines)

    # Windows y macOS: VirtualCamSink abre sin exigir v4l2loopback ni ruta `/dev/video*`
    win = detect_platform(platform_str="win32", env={})
    mac = detect_platform(platform_str="darwin", env={})
    assert win.os_key == "windows" and mac.os_key == "macos"

    calls: list[dict[str, object]] = []

    class _DummyCam:
        device = "OBS Virtual Camera"

        def send(self, frame: np.ndarray) -> None: ...
        def close(self) -> None: ...

    def _factory(**kwargs: object) -> _DummyCam:
        calls.append(dict(kwargs))
        return _DummyCam()

    monkeypatch.setattr(vcam_mod.sys, "platform", "win32")
    with VirtualCamSink(
        VirtualCamConfig(width=640, height=480, device=None), camera_factory=_factory
    ) as sink:
        assert sink.device_name == "OBS Virtual Camera"
    assert "device" not in calls[-1]

    monkeypatch.setattr(vcam_mod.sys, "platform", "darwin")
    with VirtualCamSink(
        VirtualCamConfig(width=640, height=480, device=None), camera_factory=_factory
    ) as sink:
        assert sink.device_name == "OBS Virtual Camera"
    assert "device" not in calls[-1]
