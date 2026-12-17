"""Pruebas de la ruta pegada en la terminal y de la vista previa de la imagen a importar."""

from __future__ import annotations

import os
from pathlib import Path
import unicodedata

import numpy as np
from PIL import Image
import pytest

from curituber.app.image_picker import pick_image
from curituber.app.live_prompt import LineEditor, complete_path
from curituber.app.pasted_path import image_path_problem, normalize_pasted_path
from curituber.app.term_caps import color_mode, mode_from_reply
from curituber.app.term_preview import (
    GAP,
    LEFT_MIN,
    PREVIEW_MAX_COLS,
    PREVIEW_MAX_ROWS,
    RESERVED_ROWS,
    kitty_image,
    preview_layout,
    render_ascii,
    render_blocks,
    side_by_side,
)
from curituber.app.term_sixel import encode_sixel
from curituber.app.tui import TerminalUI, visible_width


@pytest.fixture
def accented_image(tmp_path: Path) -> Path:
    """PNG dentro de una carpeta con espacios, acentos y ñ (como `~/Imágenes/...`)."""
    folder = tmp_path / "Mis Imágenes" / "año 2026"
    folder.mkdir(parents=True)
    path = folder / "mi personaje (1).png"
    Image.new("RGBA", (20, 40), (200, 30, 90, 255)).save(path)
    return path


def _shell_escape(path: Path) -> str:
    """Como lo escriben las terminales que escapan con `\\` (Konsole, Alacritty, xterm)."""
    out = str(path)
    for ch in " ()'&":
        out = out.replace(ch, "\\" + ch)
    return out


def test_pasted_path_formats_all_lead_to_the_same_file(accented_image: Path) -> None:
    p = str(accented_image)
    uri = accented_image.as_uri()
    assert "%20" in uri and "%C3%A1" in uri and "%C3%B1" in uri
    pastes = [
        p,  # Escrita a mano
        f"'{p}'",  # Comillas simples (GNOME Terminal, kitty)
        f'"{p}"',  # Comillas dobles
        f"'{p}' ",  # Con espacio al final
        f"{p}\n",  # Con salto de línea al final
        f"  {p}\r\n",  # Espacios delante y CRLF
        uri,  # URI con %20 y acentos codificados
        f"{uri}\n",
        f"'{uri}'",
        uri.replace("file:///", "file://localhost/", 1),
        f"\x1b[200~{p}\x1b[201~",  # Pegado entre corchetes sin `readline`
        unicodedata.normalize("NFD", p),  # Acentos descompuestos (macOS)
        f"x-special/nautilus-clipboard\ncopy\n{uri}\n",  # Copiado en Nautilus antiguo
    ]
    if os.name != "nt":
        # En POSIX, `\` escapa espacios y paréntesis; en Windows `\` separa carpetas.
        pastes.extend([_shell_escape(accented_image), _shell_escape(accented_image) + " "])
    for raw in pastes:
        assert normalize_pasted_path(raw) == accented_image, repr(raw)
        assert image_path_problem(normalize_pasted_path(raw)) is None  # type: ignore[arg-type]


def test_pasted_path_without_file_on_disk_and_windows_quotes(tmp_path: Path) -> None:
    assert normalize_pasted_path("") is None
    assert normalize_pasted_path("  \n ") is None
    assert normalize_pasted_path("'/tmp/no hay/foto.png' ") == Path("/tmp/no hay/foto.png")
    assert normalize_pasted_path(r"/tmp/no\ hay/foto.png") == Path("/tmp/no hay/foto.png")
    assert normalize_pasted_path("file:///tmp/no%20hay/fot%C3%B3.png") == Path(
        "/tmp/no hay/fotó.png"
    )
    # Windows: comillas dobles y `\` como separador (no es un escape).
    win = normalize_pasted_path('"C:\\Users\\Ana\\Mis imágenes\\pj.png"\r\n')
    assert str(win) == "C:\\Users\\Ana\\Mis imágenes\\pj.png"
    assert normalize_pasted_path("file:///C:/Users/Ana/pj%201.png") == Path("C:/Users/Ana/pj 1.png")
    # Varios archivos pegados a la vez: se usa el primero.
    first = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(first)
    assert normalize_pasted_path(f"{first}\n{tmp_path / 'b.png'}\n") == first
    if os.name != "nt":
        # En POSIX un nombre con `\` de verdad y escrito a mano se respeta si existe.
        odd = tmp_path / "raro\\ nombre.png"
        Image.new("RGB", (4, 4)).save(odd)
        assert normalize_pasted_path(str(odd)) == odd
    # Comilla sin cerrar escrita a mano: no rompe.
    apos = tmp_path / "it's.png"
    Image.new("RGB", (4, 4)).save(apos)
    assert normalize_pasted_path(str(apos)) == apos
    assert normalize_pasted_path("~/x.png") == Path.home() / "x.png"


def test_image_path_problem_explains_what_is_wrong(tmp_path: Path) -> None:
    assert image_path_problem(tmp_path / "falta.png") == "No existe ese archivo."
    assert "carpeta" in (image_path_problem(tmp_path) or "")
    text = tmp_path / "notas.txt"
    text.write_text("hola")
    assert "no admitido (.txt)" in (image_path_problem(text) or "")
    fake = tmp_path / "falsa.png"
    fake.write_bytes(b"esto no es un png")
    assert "No es una imagen válida" in (image_path_problem(fake) or "")
    for suffix in (".png", ".jpg", ".jpeg", ".webp", ".PNG"):
        good = tmp_path / f"ok{suffix}"
        Image.new("RGB", (8, 8), (1, 2, 3)).save(
            good, format="PNG" if "png" in suffix.lower() else None
        )
        assert image_path_problem(good) is None, suffix


def test_preview_layout_is_small_beside_the_text_and_keeps_aspect() -> None:
    # Retrato 1:2 en una terminal de 120×40: pequeña, limitada por el alto máximo.
    lay = preview_layout(500, 1000, 120, 40)
    assert lay is not None
    assert lay.left_width >= LEFT_MIN and lay.col == lay.left_width + GAP
    assert lay.rows == PREVIEW_MAX_ROWS and lay.cols <= PREVIEW_MAX_COLS
    # Con celdas de 2:1, `cols / (rows·2)` ≈ ancho/alto de la imagen.
    assert abs(lay.cols / (lay.rows * 2) - 0.5) < 0.05
    # Paisaje 3:1: limita el ancho máximo.
    wide = preview_layout(3000, 1000, 120, 40)
    assert wide is not None and wide.cols == PREVIEW_MAX_COLS
    assert abs(wide.cols / (wide.rows * 2) - 3.0) < 0.35
    # Celdas reales (10×22 px) en una terminal gráfica.
    real = preview_layout(800, 800, 160, 50, cell_aspect=2.2)
    assert real is not None and abs(real.cols / (real.rows * 2.2) - 1.0) < 0.05
    # Sin límite de tamaño ocupa todo el alto libre y nunca toca la última columna.
    big = preview_layout(500, 1000, 120, 40, max_cols=999, max_rows=999)
    assert big is not None and big.rows == 40 - RESERVED_ROWS
    wide_big = preview_layout(3000, 1000, 120, 40, max_cols=999, max_rows=999)
    assert wide_big is not None and wide_big.col + wide_big.cols == 120 - 1
    # Todo tamaño de terminal razonable: dentro de los límites.
    for cols in range(40, 260, 7):
        for rows in range(4, 80, 5):
            lay = preview_layout(640, 480, cols, rows)
            if lay is None:
                continue
            assert lay.left_width >= LEFT_MIN
            assert lay.col + lay.cols <= cols - 1
            assert 1 <= lay.rows <= min(PREVIEW_MAX_ROWS, rows - RESERVED_ROWS)
            assert lay.cols <= PREVIEW_MAX_COLS


def test_preview_layout_gives_up_when_the_terminal_is_too_small() -> None:
    assert preview_layout(500, 500, 54, 40) is None  # Demasiado estrecha
    small = preview_layout(500, 500, 60, 40)  # Justo: imagen pequeña, texto intacto
    assert small is not None and small.left_width >= LEFT_MIN and small.cols >= 12
    assert preview_layout(500, 500, 120, 8) is None  # Demasiado baja
    assert preview_layout(0, 500, 120, 40) is None


def test_quadrant_blocks_ascii_and_side_by_side_keep_columns() -> None:
    red, blue = (255, 0, 0, 255), (0, 0, 255, 255)
    rgba = np.zeros((6, 8, 4), dtype=np.uint8)  # 3 filas × 4 celdas de 2×2 píxeles
    rgba[0:2, 0:2] = blue
    rgba[0, 0] = red  # Celda 0: rojo solo arriba a la izquierda → ▘
    rgba[0:2, 2:4] = red  # Celda 1: rojo liso → █
    rgba[0, 4:6], rgba[1, 4:6] = red, blue  # Celda 2: mitad y mitad → ▀
    rgba[0:2, 6], rgba[0:2, 7] = blue, red  # Celda 3: izquierda y derecha → ▌
    rgba[2, :4] = (0, 255, 0, 255)  # Fila 1: verde arriba, abajo transparente
    lines = render_blocks(rgba)
    assert len(lines) == 3 and all(visible_width(line) == 4 for line in lines)
    assert "\x1b[38;2;255;0;0m\x1b[48;2;0;0;255m▘" in lines[0]
    assert "\x1b[38;2;255;0;0m\x1b[48;2;255;0;0m█" in lines[0]
    assert "\x1b[38;2;255;0;0m\x1b[48;2;0;0;255m▀" in lines[0]
    assert "\x1b[38;2;0;0;255m\x1b[48;2;255;0;0m▌" in lines[0]
    assert lines[1].count("\x1b[49m\x1b[38;2;0;255;0m▀") == 2  # Lo transparente no se pinta
    assert lines[2].count(" ") == 4
    assert "\x1b[38;5;196m" in render_blocks(rgba, truecolor=False)[0]
    # Sin color: más brillo, carácter más denso (rojo 30 %, verde 59 %, transparente vacío).
    assert render_ascii(np.array([[red, (0, 255, 0, 255), (0, 0, 0, 0)]], np.uint8)) == ["-+ "]

    lay = preview_layout(4, 6, 100, 30)
    assert lay is not None
    ui = TerminalUI(input_fn=lambda _: "", output_fn=lambda _: None)
    box = ui.render_box("Importar", ["Archivo : " + "x" * 80], width=lay.left_width)
    rows = side_by_side(box, lines, lay)
    assert len(rows) == max(len(box), len(lines))
    assert all(visible_width(r) == lay.col + 4 for r in rows[: len(lines)])
    assert all(visible_width(r) <= lay.left_width for r in rows[len(lines) :])


def test_line_editor_types_pastes_and_edits() -> None:
    ed = LineEditor()
    assert ed.feed("/home/ana/Imá") == [] and ed.text == "/home/ana/Imá"
    ed.feed("\x7f\x7f")  # Retroceso ×2
    assert ed.text == "/home/ana/I"
    ed.feed("\x15")  # Ctrl+U
    assert ed.text == "" and ed.pos == 0
    # Pegar una ruta: llega como pegado entre corchetes, incluso cortado en dos lecturas.
    assert ed.feed("\x1b[200~'/home/ana/Mis imágenes/pj.png' \n/otra.p") == []
    assert ed.text == ""
    assert ed.feed("ng\x1b[20") == [] and ed.text == ""
    assert ed.feed("1~") == []
    assert ed.text == "'/home/ana/Mis imágenes/pj.png'"  # Solo la primera ruta; sin Enter
    ed.set_text("")
    ed.feed("\x1b[200~x-special/nautilus-clipboard\ncopy\nfile:///a%20b.png\n\x1b[201~")
    assert ed.text == "file:///a%20b.png"  # Sin la cabecera del gestor de archivos
    # Flechas, Inicio/Fin, Supr y Ctrl+W.
    ed.set_text("/a/bc")
    ed.feed("\x1b[D\x1b[D\x1b[3~")
    assert ed.text == "/a/c" and ed.pos == 3
    ed.feed("\x1b[HX\x1bOF")
    assert ed.text == "X/a/c" and ed.pos == 5
    ed.feed("\x17")
    assert ed.text == "X/a/"
    # Enter, Tab y cancelar; una tecla de escape a medias espera a la siguiente lectura.
    assert ed.feed("\t\r") == ["tab", "enter"]
    assert ed.feed("\x1b") == [] and ed.waiting_escape
    assert ed.flush_escape() == ["cancel"]
    assert ed.feed("\x03") == ["cancel"]
    assert ed.feed("\x1b[1;5C") == []  # Ctrl+→: se mueve sin escribir nada


def test_complete_path_like_the_shell(accented_image: Path) -> None:
    folder = accented_image.parent
    sep = os.sep
    assert complete_path(str(folder.parent) + sep + "añ") == str(folder) + sep
    assert complete_path(str(folder) + sep + "mi") == str(accented_image)
    assert complete_path(str(folder) + sep + "nada") == str(folder) + sep + "nada"
    assert complete_path("'" + str(folder)) == "'" + str(folder)  # Con comillas no se toca


def test_kitty_and_sixel_sequences() -> None:
    seq = kitty_image(b"x" * 10_000, 20, 10)
    chunks = seq.split("\x1b\\")[:-1]
    assert len(chunks) == 4  # 10 000 bytes → ~13 336 en base64 → 4 trozos de 4096
    assert chunks[0].startswith("\x1b_Ga=T,f=100,q=2,C=1,c=20,r=10,m=1;")
    assert chunks[-1].startswith("\x1b_Gm=0;")

    rgba = np.zeros((13, 9, 4), dtype=np.uint8)
    rgba[:, :4] = (255, 0, 0, 255)
    rgba[5:, 4:7] = (0, 0, 255, 255)  # Lo demás, transparente
    six = encode_sixel(rgba)
    assert six.startswith('\x1bP0;1;0q"1;1;9;13') and six.endswith("\x1b\\")
    painted = _decode_sixel(six, 9, 13)
    assert np.array_equal(painted >= 0, rgba[..., 3] >= 128)
    assert len({int(c) for c in painted[:, :4].ravel()}) == 1


def _decode_sixel(data: str, width: int, height: int) -> np.ndarray:
    """Qué píxeles pinta una secuencia sixel y con qué índice de color (-1 = ninguno)."""
    body = data[data.index('"') : data.rindex("\x1b\\")]
    body = body.split(";", 3)[3].lstrip("0123456789")
    out = np.full((height, width), -1, dtype=np.int32)
    i = x = band = color = 0
    while i < len(body):
        ch = body[i]
        if ch == "#":
            j = i + 1
            while body[j].isdigit() or body[j] == ";":
                j += 1
            spec = body[i + 1 : j].split(";")
            color = int(spec[0]) if len(spec) == 1 else color
            i = j
            continue
        repeat = 1
        if ch == "!":
            j = i + 1
            while body[j].isdigit():
                j += 1
            repeat, ch, i = int(body[i + 1 : j]), body[j], j
        if ch in "$-":
            x, band = 0, band + (ch == "-")
        else:
            bits = ord(ch) - 63
            for k in range(6):
                if bits >> k & 1 and band * 6 + k < height:
                    out[band * 6 + k, x : x + repeat] = color
            x += repeat
        i += 1
    return out


def test_terminal_capabilities_from_replies_and_environment() -> None:
    assert mode_from_reply("\x1b_Gi=31;OK\x1b\\\x1b[?62;22c", {}) == "kitty"
    assert mode_from_reply("\x1b[?63;1;2;4;6;9c", {}) == "sixel"
    assert mode_from_reply("\x1b[?62;22c", {}) is None
    assert mode_from_reply("", {"TERM": "xterm-kitty"}) == "kitty"
    assert color_mode({"COLORTERM": "truecolor"}, use_color=True) == "truecolor"
    assert color_mode({"TERM": "xterm-256color"}, use_color=True) == "256"
    assert color_mode({"COLORTERM": "truecolor", "NO_COLOR": "1"}, use_color=True) == "ascii"
    assert color_mode({"COLORTERM": "truecolor"}, use_color=False) == "ascii"


def test_pick_image_retries_with_a_clear_message(accented_image: Path, tmp_path: Path) -> None:
    bad = tmp_path / "notas.txt"
    bad.write_text("x")
    valid_paste = f'"{accented_image}" ' if os.name == "nt" else _shell_escape(accented_image) + " "
    answers = iter(["/no/existe.png", f"'{bad}'", valid_paste])
    lines: list[str] = []
    ui = TerminalUI(input_fn=lambda _: next(answers), output_fn=lines.append)
    got = pick_image(ui, title="Importar", intro=["Pega la imagen"], prompt="Ruta: ")
    assert got == accented_image
    text = "\n".join(lines)
    assert "No existe ese archivo." in text and f"Ruta: {Path('/no/existe.png')}" in text
    assert "Formato no admitido (.txt)" in text

    # Enter vacío vuelve sin elegir nada.
    empty = TerminalUI(input_fn=lambda _: "", output_fn=lambda _: None)
    assert pick_image(empty, title="Importar", intro=[], prompt="Ruta: ") is None
