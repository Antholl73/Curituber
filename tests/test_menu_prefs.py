"""El menú recuerda sus ajustes al cerrar Curituber y volver a abrirlo."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import json
from pathlib import Path

import pytest

from curituber.app import menu_prefs
from curituber.app.menu import MenuSettings, TerminalMenu
from curituber.app.menu_prefs import config_dir, prefs_path


def _menu(tmp_path: Path, answers: Iterable[str] = ()) -> TerminalMenu:
    it = iter(answers)
    return TerminalMenu(
        cache_dir=tmp_path / "cache", input_fn=lambda _: next(it), output_fn=lambda _: None
    )


def _saved() -> dict:
    return json.loads(prefs_path().read_text(encoding="utf-8"))


def test_live_settings_survive_restart_through_the_menu(tmp_path: Path) -> None:
    # [5] Cámara y vista -> [5] fondo verde, [6] sin cámara en esquina, Enter volver -> [0] salir
    first = _menu(tmp_path, ["5", "5", "6", "", "0"])
    assert first.run() == 0
    assert first.settings.bg_mode == "green"
    assert first.settings.show_cam is False
    # Solo se guarda lo distinto del predeterminado
    assert _saved() == {"version": 1, "live": {"bg_mode": "green", "show_cam": False}}

    second = _menu(tmp_path)
    assert second.settings.bg_mode == "green"
    assert second.settings.show_cam is False
    assert second.settings.framing == "auto"  # Lo no tocado sigue en su predeterminado


def test_every_saved_setting_round_trips(tmp_path: Path) -> None:
    glb = tmp_path / "pj.glb"
    glb.write_bytes(b"glb")
    menu = _menu(tmp_path)
    menu.settings = MenuSettings(
        active_glb=glb,
        device=2,
        pose_model="lite",
        hands_mode="off",
        enable_face=False,
        enable_mic=False,
        bg_mode="dark",
        framing="stream",
        show_cam=False,
        mirror=False,
        prefer_gpu=False,
        virtual_cam=True,
        vcam_bg="blue",
        borderless=True,
        headless_vcam=True,
    )
    vs = menu._vs()
    vs.mode = "head"
    vs.inpaint_background = False
    vs.enable_occlusion = False
    vs.detect_scenes = False
    vs.mask_stride = 3
    vs.inpaint_stride = 4
    vs.occlusion_stride = 6
    vs.tint_strength = 0.60
    vs.scale_margin = 1.20
    vs.use_mouth_motion = True
    vs.video_path = tmp_path / "clip.mp4"  # Es de cada video: no se guarda
    vs.force_retrack = True
    menu._save_prefs()

    again = _menu(tmp_path)
    assert again.settings == menu.settings
    assert again._vs() == replace(vs, video_path=None, force_retrack=False)

    again.settings.pose_model = "full"  # Volver al predeterminado lo borra del archivo
    again._save_prefs()
    assert "pose_model" not in _saved()["live"]
    assert _saved()["live"]["hands_mode"] == "off"


def test_broken_or_outdated_values_fall_back_to_defaults(tmp_path: Path) -> None:
    path = prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    live = {
        "active_glb": str(tmp_path / "borrado.glb"),  # Avatar que ya no existe
        "pose_model": "heavy",  # Opción que no existe
        "hands_mode": "off",  # Válido: se aplica
        "mirror": 1,  # No es sí/no
        "device": True,
        "framing": None,
        "inventado": 3,
    }
    video = {"mask_stride": True, "tint_strength": 0.4, "scale_margin": 1}
    path.write_text(json.dumps({"version": 1, "live": live, "video": video}), encoding="utf-8")

    menu = _menu(tmp_path)
    assert menu.settings == MenuSettings(hands_mode="off")
    vs = menu._vs()
    assert vs.mask_stride == 0
    assert vs.tint_strength == 0.40
    assert vs.scale_margin == 1.00
    assert isinstance(vs.scale_margin, float)

    path.write_text("{ roto", encoding="utf-8")
    assert _menu(tmp_path).settings == MenuSettings()


def test_saves_only_on_change_and_keeps_sections_not_opened(tmp_path: Path) -> None:
    menu = _menu(tmp_path)
    menu._save_prefs()
    assert not prefs_path().exists()  # Nada cambió: no se crea ningún archivo

    prefs_path().write_text(
        json.dumps({"version": 1, "video": {"mode": "head"}, "futuro": {"x": 1}}), encoding="utf-8"
    )
    menu = _menu(tmp_path)
    menu.settings.mirror = False
    menu._save_prefs()  # Sin abrir «Reemplazar en video»: su sección se conserva tal cual
    assert _saved() == {
        "version": 1,
        "video": {"mode": "head"},
        "futuro": {"x": 1},
        "live": {"mirror": False},
    }
    assert not prefs_path().with_name("ajustes.json.tmp").exists()


def test_unwritable_config_dir_warns_once_and_keeps_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "no_es_carpeta"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("CURITUBER_CONFIG_DIR", str(blocker))
    menu = _menu(tmp_path)
    menu.settings.mirror = False
    menu._save_prefs()
    assert menu._status is not None
    assert menu._status[0] == "warn"
    assert "No se pudieron guardar los ajustes" in menu._status[1]

    menu._status = None
    menu.settings.show_cam = False
    menu._save_prefs()
    assert menu._status is None  # Avisa una sola vez
    assert menu.settings.mirror is False


def test_config_dir_per_platform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CURITUBER_CONFIG_DIR")
    monkeypatch.setenv("HOME", str(tmp_path))  # Carpeta personal en Linux y macOS
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # ...y en Windows

    monkeypatch.setattr(menu_prefs.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert config_dir() == tmp_path / "xdg" / "curituber"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert config_dir() == tmp_path / ".config" / "curituber"

    monkeypatch.setattr(menu_prefs.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    assert config_dir() == tmp_path / "Roaming" / "Curituber"

    monkeypatch.setattr(menu_prefs.sys, "platform", "darwin")
    assert config_dir() == tmp_path / "Library" / "Application Support" / "Curituber"
    assert prefs_path().name == "ajustes.json"
