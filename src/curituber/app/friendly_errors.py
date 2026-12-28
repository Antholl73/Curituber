"""Errores en palabras que se entienden, sin perder el error original.

`explain` reconoce los fallos típicos (sin memoria, sin internet, faltan modelos, la cámara está
ocupada, la GPU no arranca…) y devuelve qué pasó y qué hacer. El texto técnico completo (traza,
salida del importador, versión y sistema) va en `details` y se guarda en
`cache/logs/ultimo_error.txt` para poder mirarlo o pasárselo a una IA.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import platform
import sys
import traceback

AI_PROMPT = (
    "Estoy usando Curituber (app de VTuber en Python) y me salió este error. "
    "¿Qué significa, qué me falta instalar o configurar y cómo lo soluciono paso a paso?"
)


@dataclass(frozen=True)
class FriendlyError:
    """Error listo para enseñar: título, qué pasó, qué hacer y el texto técnico."""

    title: str
    reason: str
    hints: tuple[str, ...]
    details: str


@dataclass(frozen=True)
class _Rule:
    words: tuple[str, ...]  # Basta con que aparezca una (sin mayúsculas)
    reason: str
    hints: tuple[str, ...]


_DOWNLOAD_HINTS = (
    "Comprueba tu conexión a internet y vuelve a intentarlo.",
    "En [7] Gráfica y modelos IA puedes descargar los modelos de nuevo.",
)
# Del caso más concreto al más general: gana la primera regla que encaja.
_RULES = (
    _Rule(
        ("memoryerror", "out of memory", "cannot allocate memory", "bad_alloc", "sigkill"),
        "El equipo se quedó sin memoria (RAM o VRAM) durante el proceso.",
        (
            "Cierra otros programas pesados (navegador, juegos, OBS) y repite.",
            "Prueba con una imagen más pequeña (menos de 2000 px de lado).",
            "Si usas la gráfica, desactívala en [7] Gráfica y modelos IA y usa la CPU.",
        ),
    ),
    _Rule(
        ("no space left", "enospc", "errno 28"),
        "El disco está lleno: no se pudo guardar el archivo.",
        ("Libera espacio en el disco (borra avatares viejos en [3] Mis avatares) y repite.",),
    ),
    _Rule(
        ("silueta", "triángulos", "demasiado pequeña"),
        "No se encontró al personaje en la imagen (se perdió al quitar el fondo).",
        (
            "Usa una imagen con fondo liso o un PNG con fondo transparente.",
            "Que el personaje se vea entero, grande y centrado.",
            "En [4] Importar personaje pon «Recorte de fondo: forzar IS-Net» y repite.",
        ),
    ),
    _Rule(
        ("huella sha-256",),
        "Un modelo de IA se descargó dañado o incompleto.",
        _DOWNLOAD_HINTS,
    ),
    _Rule(
        (
            "urlopen error",
            "name resolution",
            "timed out",
            "connection refused",
            "connection reset",
            "network is unreachable",
            "http error",
            "certificate verify failed",
        ),
        "No se pudo descargar un archivo de internet (sin conexión o el servidor no responde).",
        _DOWNLOAD_HINTS,
    ),
    _Rule(
        ("ffmpeg", "ffprobe"),
        "Falta `ffmpeg` en el sistema para procesar audio y exportar video MP4.",
        (
            "Linux: instala `ffmpeg` (pacman -S ffmpeg / apt install ffmpeg / dnf install ffmpeg).",
            "Windows: `winget install --id Gyan.FFmpeg -e` (y abre una nueva terminal).",
            "macOS: `brew install ffmpeg`.",
        ),
    ),
    _Rule(
        ("cuda", "cudnn", "cublas", "executionprovider", "libnvinfer", "directml"),
        "La tarjeta gráfica (GPU) no se pudo usar para la IA.",
        (
            "Desactiva la gráfica en [7] Gráfica y modelos IA: con la CPU funciona igual, solo más lento.",
            "Para usar la GPU instala el extra de CUDA (ver «Usar la GPU» en el README).",
        ),
    ),
    _Rule(
        (".onnx", ".task", "modelo desconocido"),
        "Falta un modelo de IA o no se pudo abrir.",
        ("Descárgalos en [7] Gráfica y modelos IA → Descargar los que faltan.",),
    ),
    _Rule(
        ("se perdió la cámara",),
        "La cámara dejó de enviar imagen: puede haberse desconectado o la tomó otra aplicación.",
        (
            "Revisa el cable o el USB y vuelve a iniciar.",
            "Cierra otras apps que usen la cámara (OBS, navegador, Discord, Zoom).",
        ),
    ),
    _Rule(
        ("no se pudo abrir la cámara", "la cámara no está abierta", "videocapture"),
        "No se pudo abrir la cámara: puede estar desconectada o en uso por otra aplicación.",
        (
            "Cierra otras apps que usen la cámara (OBS, navegador, Discord, Zoom).",
            "Elige otra cámara en [5] Cámara y vista → Cámara, o pruébala ahí mismo con «Probar cámara y seguimiento».",
        ),
    ),
    _Rule(
        ("v4l2loopback", "pyvirtualcam", "cámara virtual", "virtual camera", "unity capture"),
        "La cámara virtual no está disponible en este equipo.",
        ("Sigue los pasos de [6] OBS y cámara virtual para activarla.",),
    ),
    _Rule(
        ("glfw", "opengl", "moderngl", "no se pudo crear la ventana", "failed to open display"),
        "No se pudo abrir la ventana 3D (sin sesión gráfica o drivers de vídeo sin OpenGL).",
        (
            "Ejecuta Curituber desde tu escritorio, no por SSH ni en una TTY.",
            "Actualiza los drivers de la tarjeta gráfica (OpenGL 3.3 o superior).",
        ),
    ),
    _Rule(
        ("esqueleto (skin)", "buffer binario gltf"),
        "Ese archivo .glb no es un modelo riggeado (no tiene esqueleto).",
        ("Usa un .glb exportado con su esqueleto (Armature/Skin), o importa una imagen.",),
    ),
    _Rule(
        ("cannot identify image", "unidentifiedimageerror", "truncated"),
        "La imagen está dañada o no es de un formato que se pueda leer.",
        ("Ábrela y vuelve a guardarla como PNG o JPG, y prueba de nuevo.",),
    ),
    _Rule(
        ("modulenotfounderror", "no module named", "importerror"),
        "Falta una dependencia de Python o está mal instalada.",
        ("Reinstala las dependencias con `uv sync` en la carpeta de Curituber.",),
    ),
    _Rule(
        ("permissionerror", "permission denied", "errno 13"),
        "No hay permiso para leer o escribir un archivo o dispositivo.",
        (
            "Comprueba que puedes abrir ese archivo o carpeta con tu usuario.",
            "Si es la cámara, en Linux tu usuario debe estar en el grupo `video`.",
        ),
    ),
    _Rule(
        ("filenotfounderror", "no such file", "no se encontró"),
        "No se encontró un archivo que hacía falta.",
        ("Comprueba que el archivo sigue en su sitio (no se movió ni se borró).",),
    ),
)
_FALLBACK = _Rule(
    (),
    "Ocurrió un error inesperado.",
    ("Mira los detalles técnicos o cópialos y pásaselos a una IA para saber qué falta.",),
)


def _chain(exc: BaseException) -> list[BaseException]:
    """La excepción y las que la causaron (`raise ... from`), de la última a la primera."""
    out: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        out.append(cur)
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return out


def technical_text(exc: BaseException, action: str) -> str:
    """Todo lo que hace falta para diagnosticar: contexto, traza y salida del importador."""
    from curituber import __version__

    system = f"{platform.system()} {platform.release()} ({platform.machine()})"
    lines = [
        f"Curituber {__version__} · Python {platform.python_version()} · {system}",
        f"Acción: {action}",
        f"Fecha: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "".join(traceback.format_exception(exc)).rstrip(),
    ]
    for item in _chain(exc):
        extra = getattr(item, "details", "")
        if extra:
            lines.extend(("", "--- Salida del proceso de importación ---", str(extra).rstrip()))
    return "\n".join(lines)


def _messages(exc: BaseException) -> str:
    """Solo los mensajes de error (no la traza: sus rutas de archivo confundirían las reglas)."""
    parts: list[str] = []
    for item in _chain(exc):
        parts.append(f"{type(item).__name__}: {item}")
        extra = str(getattr(item, "details", "") or "").strip().splitlines()
        parts.extend(extra[-3:])  # Del importador, las últimas líneas son el error en sí
    return "\n".join(parts).lower()


def _missing_file(exc: BaseException) -> str:
    """Nombre del archivo que falta, si el error lo dice."""
    for item in _chain(exc):
        name = getattr(item, "filename", None) or str(item).rpartition(": ")[2].strip("'\" ")
        if name and ("/" in name or "\\" in name or "." in name):
            return Path(name).name
    return ""


def explain(exc: BaseException, *, title: str, action: str = "") -> FriendlyError:
    """Traduce `exc` a un mensaje claro con pasos a seguir."""
    details = technical_text(exc, action or title)
    haystack = _messages(exc)
    for rule in _RULES:
        if any(word in haystack for word in rule.words):
            reason = rule.reason
            missing = _missing_file(exc) if rule is _RULES[-1] else ""
            if missing:
                reason = f"No se encontró el archivo «{missing}»."
            return FriendlyError(title, reason, rule.hints, details)
    return FriendlyError(title, _FALLBACK.reason, _FALLBACK.hints, details)


def save_details(report: FriendlyError, cache_dir: Path | None = None) -> Path | None:
    """Guarda el texto técnico en `cache/logs/ultimo_error.txt` (o `None` si no se puede)."""
    from curituber.assets.mannequin import get_cache_dir

    path = get_cache_dir(cache_dir) / "logs" / "ultimo_error.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{report.title}\n{report.reason}\n\n{report.details}\n", "utf-8")
    except OSError:
        return None
    return path


def text_for_ai(report: FriendlyError) -> str:
    """Pregunta lista para pegar en una IA, con el error completo."""
    return f"{AI_PROMPT}\n\n{report.title}: {report.reason}\n\n```\n{report.details}\n```\n"


def print_cli_error(report: FriendlyError, log: Path | None, *, debug: bool) -> None:
    """Versión para la línea de comandos (`curituber import-avatar ...`)."""
    out = sys.stderr
    print(f"\n✗ {report.title}: {report.reason}", file=out)
    for hint in report.hints:
        print(f"  • {hint}", file=out)
    if debug:
        print(f"\n{report.details}", file=out)
    else:
        where = f" (guardado en {log})" if log else ""
        print(f"\n  Error original{where}: vuelve a ejecutar con --debug para verlo.", file=out)
