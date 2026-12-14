"""Pruebas de los errores legibles: explicación, error original guardado, menú y CLI."""

from __future__ import annotations

from pathlib import Path
import sys
import urllib.error

import pytest

from curituber.app import error_screen
from curituber.app.cli import main as cli_main
from curituber.app.friendly_errors import AI_PROMPT, explain, save_details, text_for_ai
from curituber.app.menu import TerminalMenu
from curituber.avatar.pipeline import ImporterError, _run_worker


def _raised(exc: BaseException) -> BaseException:
    """La excepción tras lanzarla de verdad (para que tenga traza)."""
    try:
        raise exc
    except BaseException as caught:  # noqa: BLE001
        return caught


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (MemoryError(), "sin memoria"),
        (urllib.error.URLError("[Errno -3] Temporary failure in name resolution"), "descargar"),
        (RuntimeError("No se pudo abrir la cámara 0."), "cámara"),
        (RuntimeError("Se perdió la cámara: dejó de enviar imagen."), "dejó de enviar"),
        (RuntimeError("No se pudo inicializar GLFW (¿sesión gráfica activa?)"), "ventana 3D"),
        (ValueError("x.onnx: huella SHA-256 inesperada"), "dañado"),
        (FileNotFoundError("No se encontró la imagen de referencia: a.png"), "No se encontró"),
        (ModuleNotFoundError("No module named 'mediapipe'"), "dependencia"),
        (
            ImporterError(
                "Error en el importador: ValueError: La imagen no contiene silueta visible.",
                "Traceback (most recent call last):\n  File 'onnx_runner.py'\n"
                "ValueError: La imagen no contiene silueta visible tras segmentar el fondo.",
            ),
            "personaje",
        ),
        (
            ImporterError("Error en el importador: el sistema cerró (SIGKILL, ¿sin memoria?)"),
            "memoria",
        ),
        (ZeroDivisionError("division by zero"), "inesperado"),
    ],
)
def test_errors_are_explained_in_plain_words(exc: BaseException, expected: str) -> None:
    report = explain(_raised(exc), title="No se pudo importar el personaje")
    assert expected in report.reason
    assert report.hints and all(hint.endswith((".", ")", "»")) for hint in report.hints)
    # El error original va entero en los detalles, con el contexto para diagnosticarlo.
    assert "Traceback" in report.details and type(exc).__name__ in report.details
    assert "Curituber" in report.details and "Python" in report.details


def test_original_error_is_saved_and_ready_for_an_ai(tmp_path: Path) -> None:
    report = explain(_raised(RuntimeError("No se pudo abrir la cámara 2.")), title="En vivo")
    log = save_details(report, tmp_path)
    assert log == tmp_path / "logs" / "ultimo_error.txt"
    assert "No se pudo abrir la cámara 2." in log.read_text("utf-8")
    text = text_for_ai(report)
    assert text.startswith(AI_PROMPT) and report.details in text


def test_importer_keeps_the_whole_output_of_the_subprocess() -> None:
    code = "import sys; print('cargando modelos'); raise ValueError('La silueta quedó demasiado pequeña')"
    with pytest.raises(ImporterError) as info:
        _run_worker([sys.executable, "-c", code])
    assert "La silueta quedó demasiado pequeña" in str(info.value)
    assert "Traceback" in info.value.details and "cargando modelos" in info.value.details
    report = explain(info.value, title="Importar")
    assert "No se encontró al personaje" in report.reason
    assert "--- Salida del proceso de importación ---" in report.details


def test_menu_shows_a_readable_error_and_lets_copy_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: TerminalMenu) -> None:
        raise RuntimeError("No se pudo abrir la cámara 0.")

    monkeypatch.setattr(TerminalMenu, "action_run_live", boom)
    copied: list[str] = []
    monkeypatch.setattr(
        error_screen, "copy_to_clipboard", lambda text: (copied.append(text) or True, "wl-copy")
    )
    # Menú → [1] en vivo falla → pantalla de error: [1] copiar, [0] volver → Esc sale.
    keys = iter(["1", "1", "0", "ESC"])
    lines: list[str] = []
    menu = TerminalMenu(cache_dir=tmp_path, output_fn=lines.append, key_fn=lambda: next(keys))
    assert menu.run() == 0
    text = "\n".join(lines)
    assert "No se pudo iniciar el modo en vivo" in text
    assert "No se pudo abrir la cámara: puede estar" in text  # El motivo, en claro
    assert "Qué puedes hacer" in text and "Error original guardado en:" in text
    assert "✓ Copiado (wl-copy)" in text
    assert copied and copied[0].startswith(AI_PROMPT) and "Traceback" in copied[0]
    assert (tmp_path / "logs" / "ultimo_error.txt").is_file()


def test_cli_explains_errors_and_shows_the_original_with_debug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CURITUBER_CACHE_DIR", str(tmp_path))
    missing = tmp_path / "no_existe.png"
    assert cli_main(["import-avatar", str(missing)]) == 1
    err = capsys.readouterr().err
    assert "✗ No se pudo importar el personaje" in err and "--debug" in err
    assert "No se encontró el archivo «no_existe.png»" in err and "Traceback" not in err
    assert (tmp_path / "logs" / "ultimo_error.txt").is_file()

    assert cli_main(["--debug", "import-avatar", str(missing)]) == 1
    assert "Traceback" in capsys.readouterr().err
