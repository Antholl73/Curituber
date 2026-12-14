"""Pruebas del avatar girando en el menú: caché de fotogramas, panel lateral y fallos."""

from __future__ import annotations

import os
from pathlib import Path
import re

import numpy as np
import pytest

from curituber.app import model_spin, spin_cache
from curituber.app.model_spin import KITTY_SPIN_ID, MenuSpin, SpinPanel, spin_area
from curituber.app.spin_cache import SpinJob, load_strip, save_strip, spin_cache_path
from curituber.app.term_caps import TermInfo
from curituber.app.tui import MenuItem, TerminalUI

_CUP = re.compile(r"\x1b\[(\d+);(\d+)H")  # Mover el cursor a fila;columna


def _frames(n: int = 4, h: int = 40, w: int = 20) -> list[np.ndarray]:
    out = []
    for i in range(n):
        f = np.zeros((h, w, 4), dtype=np.uint8)
        f[5:35, 2 + i % 10 : 8 + i % 10] = (200, (40 * i) % 256, 90, 255)  # Una figura que se mueve
        out.append(f)
    return out


def test_cache_path_lives_in_turntable_and_changes_with_the_file(tmp_path: Path) -> None:
    glb = tmp_path / "ana_0123456789ab.glb"
    glb.write_bytes(b"uno")
    first = spin_cache_path(glb, tmp_path)
    assert first.parent == tmp_path / "turntable"
    assert first.name.startswith("ana_0123456789ab_") and first.suffix == ".png"
    assert spin_cache_path(glb, tmp_path) == first  # Estable mientras no cambie
    glb.write_bytes(b"otro contenido")
    os.utime(glb, ns=(1, 2))
    assert spin_cache_path(glb, tmp_path) != first
    assert spin_cache_path(glb, tmp_path, frames=12) != spin_cache_path(glb, tmp_path)


def test_strip_round_trip_and_old_versions_are_pruned(tmp_path: Path) -> None:
    frames = _frames()
    old = tmp_path / "ana_aaaaaaaaaaaa.png"
    other = tmp_path / "bea_bbbbbbbbbbbb.png"
    save_strip(frames, old)
    save_strip(frames, other)
    new = tmp_path / "ana_cccccccccccc.png"
    save_strip(frames, new)
    back = load_strip(new, frames=4)
    assert all(np.array_equal(a, b) for a, b in zip(frames, back, strict=True))
    assert not old.exists() and other.exists()  # Solo se borra la versión vieja del mismo
    assert not list(tmp_path.glob(".*.tmp"))
    with pytest.raises(ValueError):
        load_strip(new, frames=3)
    with pytest.raises(ValueError):
        save_strip([frames[0], frames[0][:10]], new)


def test_job_uses_the_cache_without_rendering(tmp_path: Path, monkeypatch) -> None:
    glb = tmp_path / "a.glb"
    glb.write_bytes(b"x")
    save_strip(_frames(spin_cache.SPIN_FRAMES), spin_cache_path(glb, tmp_path))
    monkeypatch.setattr(spin_cache.subprocess, "Popen", _no_popen)
    job = SpinJob(glb, tmp_path)
    frames = job.frames()
    assert frames is not None and len(frames) == spin_cache.SPIN_FRAMES
    assert not job.failed and not job.pending


def _no_popen(*_args, **_kwargs):
    raise AssertionError("no debía lanzar el render")


class _FailedProc:
    def poll(self) -> int:
        return 1


def test_job_reports_a_failed_render(tmp_path: Path, monkeypatch) -> None:
    glb = tmp_path / "roto.glb"
    glb.write_bytes(b"no es un glb")
    calls: list[list[str]] = []

    def fake_popen(cmd, **_kwargs):
        calls.append(cmd)
        return _FailedProc()

    monkeypatch.setattr(spin_cache.subprocess, "Popen", fake_popen)
    job = SpinJob(glb, tmp_path)
    assert calls and calls[0][1:3] == ["-m", "curituber.app._spin_worker"]
    assert job.frames() is None and job.failed
    assert job.frames() is None  # No se reintenta


def test_spin_area_only_when_menu_and_avatar_fit() -> None:
    wide = TermInfo(cols=140, rows=40)
    area = spin_area(wide, 94, 22)
    assert area is not None and area.left_width == 94 and area.col == 96
    assert area.cols == model_spin.SPIN_MAX_COLS and area.rows == model_spin.SPIN_MAX_ROWS
    narrow = spin_area(TermInfo(cols=100, rows=40), 94, 22)
    assert narrow is not None and narrow.left_width == 100 - 2 - model_spin.SPIN_MAX_COLS - 1
    assert spin_area(TermInfo(cols=80, rows=40), 94, 22) is None  # El menú quedaría estrecho
    assert spin_area(wide, 94, 40) is None  # La pantalla se desplazaría


class _ReadyJob:
    def __init__(self, frames: list[np.ndarray] | None, failed: bool = False) -> None:
        self.glb = Path("x.glb")
        self._frames = frames
        self.failed = failed

    def frames(self) -> list[np.ndarray] | None:
        return self._frames

    def close(self) -> None:
        pass


def _panel(monkeypatch, mode: str, job: _ReadyJob) -> SpinPanel:
    term = TermInfo(cols=140, rows=40, cell_w=10, cell_h=20)
    monkeypatch.setattr(model_spin, "detect_preview_mode", lambda **_: mode)
    monkeypatch.setattr(model_spin, "terminal_info", lambda: term)
    ui = TerminalUI(key_fn=lambda: "ESC")
    return SpinPanel(ui, job)  # type: ignore[arg-type]


def test_panel_draws_each_frame_in_the_same_cells(monkeypatch) -> None:
    panel = _panel(monkeypatch, "truecolor", _ReadyJob(_frames()))
    width = panel.menu_width(22)
    assert width is not None
    shots = [panel.draw(22) for _ in range(5)]
    for shot in shots:
        assert shot.startswith("\x1b7") and shot.endswith("\x1b8")  # El cursor vuelve
    assert shots[0] != shots[1] and shots[0] == shots[4]  # 4 fotogramas: vuelve a empezar
    cells = [_CUP.findall(shot) for shot in shots]
    assert cells[0] and all(c == cells[0] for c in cells)  # Mismas celdas: tapa al anterior
    assert len({col for _, col in cells[0]}) == 1  # Todas las filas, en la misma columna
    assert int(cells[0][0][1]) > width + 1  # A la derecha del menú, con hueco


def test_panel_kitty_and_sixel_replace_the_previous_frame(monkeypatch) -> None:
    kitty = _panel(monkeypatch, "kitty", _ReadyJob(_frames()))
    shot = kitty.draw(22)
    assert f"i={KITTY_SPIN_ID},p=1" in shot and "a=T" in shot
    assert f"i={KITTY_SPIN_ID}" in kitty.close()
    sixel = _panel(monkeypatch, "sixel", _ReadyJob(_frames()))
    assert "\x1bP0;0;0q" in sixel.draw(22)  # Lo transparente se pinta de fondo


def test_panel_draws_nothing_until_frames_exist(monkeypatch) -> None:
    panel = _panel(monkeypatch, "truecolor", _ReadyJob(None))
    assert panel.draw(22) == ""
    failed = _panel(monkeypatch, "truecolor", _ReadyJob(None, failed=True))
    assert failed.menu_width(22) is None  # El menú vuelve a su ancho normal
    off = _panel(monkeypatch, "off", _ReadyJob(_frames()))
    assert off.menu_width(22) is None


def test_menu_spin_never_breaks_the_menu(tmp_path: Path, monkeypatch) -> None:
    ui = TerminalUI(key_fn=lambda: "ESC")
    assert MenuSpin(ui, tmp_path).panel_for(None, 22) is None  # En pruebas no hay terminal
    monkeypatch.setattr(TerminalUI, "real_terminal", property(lambda _self: True))
    monkeypatch.setattr(model_spin, "terminal_info", lambda: TermInfo(cols=140, rows=40))
    monkeypatch.setattr(model_spin, "detect_preview_mode", lambda **_: "truecolor")
    spin = MenuSpin(ui, tmp_path)
    assert spin.panel_for(tmp_path / "no_existe.glb", 22) is None
    bad = tmp_path / "roto.glb"
    bad.write_bytes(b"no es un glb")
    monkeypatch.setattr(spin_cache.subprocess, "Popen", lambda *a, **k: _FailedProc())
    shown = spin.panel_for(bad, 22)
    assert shown is not None  # Mientras se renderiza ya se le deja sitio
    assert shown[0].draw(22) == ""  # El render falló: no se dibuja nada
    assert spin.panel_for(bad, 22) is None  # Y el menú vuelve a ser el de siempre
    spin.close()


def test_select_ignores_the_animation_outside_a_real_terminal() -> None:
    class _Boom:
        interval = 0.1

        def draw(self, menu_lines: int) -> str:
            raise AssertionError("no debía animarse")

    ui = TerminalUI(key_fn=iter(["DOWN", "ENTER"]).__next__, output_fn=lambda _l: None)
    items = [MenuItem("a", "Uno", key="1"), MenuItem("b", "Dos", key="2")]
    assert ui.select("Menú", items, animation=_Boom(), width=70) == ("b", "ENTER")
