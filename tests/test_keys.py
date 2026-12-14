"""Pruebas del teclado de la TUI: teclas raras, respuestas de la terminal y entradas acumuladas."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from curituber.app.keys import decode_key
from curituber.app.menu import run_menu
from curituber.app.tui import MenuItem, TerminalUI


class _Keyboard:
    """Bytes que llegan del teclado; `more` da el siguiente o b"" si ya no hay."""

    def __init__(self, raw: bytes) -> None:
        self.rest = list(raw)

    def more(self, _wait: float) -> bytes:
        return bytes([self.rest.pop(0)]) if self.rest else b""


def _decode(raw: bytes) -> str:
    """Traduce `raw` como si llegara del teclado de golpe."""
    return decode_key(raw[:1], _Keyboard(raw[1:]).more)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"\x1b[A", "UP"),
        (b"\x1b[B", "DOWN"),
        (b"\x1bOD", "LEFT"),
        (b"\x1b[1;5C", "RIGHT"),  # Ctrl+→
        (b"\x1b[H", "HOME"),
        (b"\x1b[4~", "END"),
        (b"\x1b", "ESC"),
        (b"\r", "ENTER"),
        (b"\x7f", "BACKSPACE"),
        ("ñ".encode(), "ñ"),
        (b"3", "3"),
    ],
)
def test_keys_are_decoded(raw: bytes, expected: str) -> None:
    assert _decode(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        b"\x1b[3~",  # Supr
        b"\x1b[5~",  # RePág
        b"\x1bOP",  # F1
        b"\x1bx",  # Alt+x
        b"\x1b[?62;4c",  # Respuesta DA1 que llegó tarde
        b"\x1b_Gi=31;OK\x1b\\",  # Respuesta de imagen kitty que llegó tarde
        b"\x1b]11;rgb:0000/0000/0000\x07",  # Respuesta OSC
    ],
)
def test_unused_keys_and_terminal_replies_do_not_count_as_esc(raw: bytes) -> None:
    """Antes, Supr o F1 en el menú principal contaban como Esc y cerraban el programa."""
    assert _decode(raw) == ""


def test_terminal_reply_is_read_whole_and_its_digits_do_not_pick_options() -> None:
    keyboard = _Keyboard(b"_Gi=31;OK\x1b\\1")
    assert decode_key(b"\x1b", keyboard.more) == ""
    assert keyboard.rest == list(b"1")  # Solo queda la tecla de después


def test_select_ignores_keys_that_change_nothing() -> None:
    keys: Iterator[str] = iter(["", "", "DOWN", "", "ENTER"])
    ui = TerminalUI(output_fn=lambda _: None, key_fn=lambda: next(keys))
    items = [MenuItem("a", "A", key="1"), MenuItem("b", "B", key="2")]
    assert ui.select("Prueba", items) == ("b", "ENTER")


def test_end_of_input_is_remembered_and_closes_the_text_menu() -> None:
    """Con la entrada redirigida y acabada, el menú salía y entraba sin fin."""

    def no_more_input(_prompt: str) -> str:
        raise EOFError

    ui = TerminalUI(input_fn=no_more_input, output_fn=lambda _: None)
    assert ui.ask_text("? ") == "" and ui.input_closed
    lines: list[str] = []
    answers = iter(["", "5"])

    def answer(_prompt: str) -> str:
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    assert run_menu(input_fn=answer, output_fn=lines.append) == 0
    assert len(lines) < 400


def test_lost_camera_is_reported_instead_of_waiting_forever() -> None:
    from curituber.capture.camera import CameraConfig, WebcamCapture

    class _DeadCap:
        def read(self) -> tuple[bool, None]:
            return False, None

    cam = WebcamCapture(CameraConfig(async_capture=False))
    cam._cap = _DeadCap()  # type: ignore[assignment]
    reads = [cam.read_rgb() for _ in range(100)]
    assert all(r is None for r in reads) and cam.lost
