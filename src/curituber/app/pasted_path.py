"""Rutas escritas a mano o pegadas en la terminal.

Al copiar un archivo en el gestor de archivos y pegarlo en la terminal, cada sistema escribe su
ruta a su manera: entre comillas simples o dobles, con los espacios escapados con `\\`, como URI
`file:///...` con `%20` y acentos codificados, con un espacio o un salto de línea al final, o (en
Windows) entre comillas dobles. Aquí se deja todo
en una ruta normal y se comprueba que sea una imagen que el importador sepa leer.
"""

from __future__ import annotations

from pathlib import Path
import re
import shlex
import unicodedata
from urllib.parse import unquote, urlsplit

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v")

# Marcas de "pegado entre corchetes" que algunas terminales mandan alrededor de lo pegado.
_PASTE_MARKS = re.compile(r"\x1b\[20[01]~")
# Ruta de Windows: `C:\...`, `C:/...` o red `\\servidor\...`.
_WINDOWS_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\])")


def _strip_quotes(text: str) -> str:
    """Quita un par de comillas que envuelva todo el texto."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].strip()
    return text


def _from_file_uri(text: str) -> str:
    """`file:///home/ana/Im%C3%A1genes/pj.png` → `/home/ana/Imágenes/pj.png` (y `C:/...`)."""
    parts = urlsplit(text)
    path = unquote(parts.path)
    if parts.netloc and parts.netloc not in ("localhost", "127.0.0.1"):
        return f"//{parts.netloc}{path}"  # Recurso de red: file://servidor/carpeta
    # En Windows `file:///C:/...` deja una barra delante de la unidad.
    if len(path) >= 3 and path[0] == "/" and path[2] == ":":
        path = path[1:]
    return path


def _unescape_shell(text: str) -> str:
    """Deshace comillas y `\\ ` como lo haría la shell; si no es un solo argumento, lo deja."""
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:  # Comilla sin cerrar (p. ej. `it's.png` escrito a mano)
        return _strip_quotes(text)
    return tokens[0] if len(tokens) == 1 else text


def first_pasted_line(raw: str) -> str:
    """Primera línea con una ruta de lo pegado (varios archivos o salto final → la primera).

    Se saltan las cabeceras que algunos gestores de archivos ponen delante al copiar
    (`x-special/nautilus-clipboard`, `copy`, `cut`).
    """
    text = _PASTE_MARKS.sub("", raw).replace("\x00", "").replace("\r", "\n")
    for line in text.split("\n"):
        clean = line.strip()
        if clean and not clean.startswith("x-special/") and clean not in ("copy", "cut"):
            return clean
    return ""


def _candidates(raw: str) -> list[str]:
    """Interpretaciones posibles de lo escrito, de la más probable a la menos."""
    text = first_pasted_line(raw)
    if not text:
        return []
    out: list[str] = []
    inner = _strip_quotes(text)
    if _WINDOWS_PATH.match(inner):
        out.append(inner)  # En Windows la `\` separa carpetas: no se toca
    else:
        unescaped = _unescape_shell(text)
        if unescaped.lower().startswith("file:"):
            unescaped = _from_file_uri(unescaped)
        out.append(unescaped)
        out.append(inner)  # Ruta escrita a mano con `\` de verdad en el nombre
    if text.lower().startswith("file:"):
        out.append(_from_file_uri(text))
    # Acentos: macOS guarda los nombres descompuestos (NFD); Linux, tal como llegan.
    for form in ("NFC", "NFD"):
        out.extend(unicodedata.normalize(form, item) for item in list(out))
    unique: list[str] = []
    for item in out:
        if item and item not in unique:
            unique.append(item)
    return unique


def normalize_pasted_path(raw: str) -> Path | None:
    """Convierte lo escrito o pegado en una ruta; `None` si no hay nada.

    Si alguna interpretación existe en disco, gana esa; si no, se devuelve la más probable
    para que el mensaje de error muestre lo que se buscó.
    """
    options = [Path(item).expanduser() for item in _candidates(raw)]
    if not options:
        return None
    for option in options:
        try:
            if option.exists():
                return option
        except OSError:  # Nombre demasiado largo o caracteres no válidos en este sistema
            continue
    return options[0]


def image_path_problem(path: Path) -> str | None:
    """Motivo claro por el que `path` no sirve como imagen de entrada (`None` si sirve)."""
    try:
        exists = path.exists()
    except OSError:
        exists = False
    if not exists:
        return "No existe ese archivo."
    if path.is_dir():
        return "Es una carpeta: elige una imagen de dentro."
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        kind = path.suffix or "sin extensión"
        return f"Formato no admitido ({kind}): usa PNG, JPG o WEBP."
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, UnidentifiedImageError, SyntaxError, ValueError):
        return "No es una imagen válida o está dañada."
    return None


def video_path_problem(path: Path) -> str | None:
    """Motivo claro por el que `path` no sirve como video de entrada (`None` si sirve)."""
    try:
        exists = path.exists()
    except OSError:
        exists = False
    if not exists:
        return "No existe ese archivo."
    if path.is_dir():
        return "Es una carpeta: elige un video de dentro."
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        kind = path.suffix or "sin extensión"
        return f"Formato no admitido ({kind}): usa MP4, MKV, MOV o WEBM."
    return None
