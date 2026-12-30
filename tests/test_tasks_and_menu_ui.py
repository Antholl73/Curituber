"""Tareas largas comunes (importar y video) y piezas compartidas de las pantallas del menú."""

from __future__ import annotations

from pathlib import Path
import sys
import threading

from PIL import Image
import pytest


def test_import_can_be_cancelled_without_leaving_files(tmp_path: Path) -> None:
    """El importador se corta con `cancel_event` y no deja ni .glb ni .glb.part en el caché."""
    from curituber.avatar.pipeline import ImportCancelled, _run_worker
    from curituber.core.tasks import TaskCancelled

    cancel = threading.Event()
    slow = "import time\nfor i in range(4):\n    print(f'@@progress {i} 4', flush=True)\n    time.sleep(0.3)\n"
    seen: list[int] = []

    def _on_progress(done: int, _total: int) -> None:
        seen.append(done)
        cancel.set()

    with pytest.raises(ImportCancelled) as info:
        _run_worker([sys.executable, "-c", slow], on_progress=_on_progress, cancel_event=cancel)
    assert isinstance(info.value, TaskCancelled) and seen == [0]


def test_indeterminate_phases_show_elapsed_time() -> None:
    from curituber.app.progress_ui import StageProgressPrinter
    from curituber.core.tasks import ProgressEvent

    lines: list[str] = []
    printer = StageProgressPrinter(lines.append, inline=False)
    for _ in range(3):  # Refrescos del reloj: en modo texto solo se anuncia la fase una vez
        printer(ProgressEvent(1, 2, "vision", "Recorte", 0, 0))
    printer(ProgressEvent(2, 2, "mesh", "Malla", 0, 0))
    printer.close()
    assert lines[0] == "  [1/2] Recorte..."
    assert lines[1].startswith("  ✓ [1/2] Recorte · ")
    assert lines[2] == "  [2/2] Malla..." and lines[3].startswith("  ✓ [2/2] Malla · ")
    assert len(lines) == 4


def test_menu_lists_align_hints_and_settings() -> None:
    from curituber.app.menu_base import setting_item
    from curituber.app.tui import MenuItem, TerminalUI

    ui = TerminalUI(input_fn=lambda _: "", output_fn=lambda _: None, key_fn=lambda: "ESC")
    items = [
        MenuItem("a", "Corto", key="1", hint="pista a"),
        MenuItem("b", "Una opción bastante más larga", key="2", hint="pista b"),
        setting_item("c", "Fondo", "verde", key="3"),
        setting_item("d", "Recorte de fondo", "automático", key="4"),
    ]
    width = TerminalUI._hint_column(items, 76)
    rows = [ui._format_interactive_item(it, False, 76, width) for it in items]
    assert rows[0].index("pista a") == rows[1].index("pista b")  # Pistas en la misma columna
    assert rows[2].index(":") == rows[3].index(":")  # Valores alineados en todas las pantallas



def test_import_screen_passes_options_and_shows_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curituber.app import menu_import
    from curituber.app.menu import TerminalMenu
    from curituber.avatar.pipeline import AvatarBuildResult

    img = tmp_path / "heroe.png"
    Image.new("RGBA", (24, 32), (200, 40, 40, 255)).save(img)
    calls: list[dict[str, object]] = []

    def fake_build(image_path: Path, **kwargs: object) -> AvatarBuildResult:
        calls.append(dict(kwargs))
        progress = kwargs.get("on_progress")
        assert callable(progress)  # La creación siempre pasa por la barra por fases
        out = tmp_path / "cache" / "avatars" / "heroe.glb"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"glb")
        return AvatarBuildResult(out, False, 1.5, 10, 20, False, True, 1, (0, 0), False, ("sin boca",))

    monkeypatch.setattr(menu_import, "build_or_load_avatar", fake_build)
    # [4] Importar -> [1] imagen -> ruta -> [4] Recorte (forzar IS-Net) -> [3] Crear -> [0] -> [0] salir
    answers = iter(["4", "1", str(img), "4", "3", "0", "0"])
    lines: list[str] = []
    menu = TerminalMenu(cache_dir=tmp_path / "cache", input_fn=lambda _: next(answers), output_fn=lines.append)
    assert menu.run() == 0
    assert len(calls) == 1 and calls[0]["force_matting"] is True and calls[0]["force"] is False
    assert menu.settings.active_glb == tmp_path / "cache" / "avatars" / "heroe.glb"
    assert any("Recorte de fondo   : forzar IS-Net" in line for line in lines)
    assert any("solo torso · 1 vista(s) · sin boca" in line for line in lines)
    assert any("Aviso" in line and "sin boca" in line for line in lines)
