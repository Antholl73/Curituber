"""Lectura de video, extracción de envolvente de audio y exportación MP4 con ffmpeg."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import TracebackType
from typing import IO, Self

import cv2
import numpy as np

from curituber.video.contracts import VideoMeta


def _win_creationflags() -> int:
    """Evita abrir consolas negras al lanzar `ffmpeg`/`ffprobe` en Windows."""
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if sys.platform == "win32" else 0


def _find_ffmpeg_tool(name: str) -> str | None:
    """Busca `ffmpeg`/`ffprobe` en PATH y en rutas habituales de macOS y Windows."""
    found = shutil.which(name)
    if found is not None:
        return found
    candidates: list[Path] = []
    if sys.platform == "darwin":
        candidates.extend((Path("/opt/homebrew/bin") / name, Path("/usr/local/bin") / name))
    elif sys.platform == "win32":
        exe = f"{name}.exe"
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe)
        candidates.append(Path("C:/ProgramData/chocolatey/bin") / exe)
        candidates.append(Path.home() / "scoop" / "shims" / exe)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def require_ffmpeg() -> str:
    """Devuelve la ruta de `ffmpeg` o lanza un error claro con cómo instalarlo según el SO."""
    exe = _find_ffmpeg_tool("ffmpeg")
    if exe is None:
        if sys.platform == "win32":
            hint = "Instálalo en Windows con: winget install --id Gyan.FFmpeg -e"
        elif sys.platform == "darwin":
            hint = "Instálalo en macOS con: brew install ffmpeg"
        else:
            hint = "Instálalo en Linux con tu gestor de paquetes (pacman -S ffmpeg / apt install ffmpeg / dnf install ffmpeg)."
        raise RuntimeError(
            f"No se encontró `ffmpeg` en el sistema (necesario para audio y exportar MP4). {hint}"
        )
    return exe


def _has_audio_stream(video_path: Path) -> bool:
    """True si el archivo contiene al menos una pista de audio (comprobado con ffprobe)."""
    ffprobe = _find_ffmpeg_tool("ffprobe")
    if ffprobe is None:
        return False
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        creationflags=_win_creationflags(),
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def probe_video(video_path: Path) -> VideoMeta:
    """Lee resolución, FPS, número real de frames y presencia de audio del video."""
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"No se encontró el video de entrada: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV no pudo abrir el video: {src}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 1.0 or fps > 240.0:
            fps = 30.0
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if frame_count <= 0:
            # Algunos contenedores WebM/MKV no informan nb_frames en cabecera: contar manualmente.
            count = 0
            while cap.grab():
                count += 1
            frame_count = count
    finally:
        cap.release()

    if width <= 0 or height <= 0 or frame_count <= 0:
        raise ValueError(f"El video no tiene frames válidos: {src}")

    return VideoMeta(
        path=src.resolve(),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        has_audio=_has_audio_stream(src),
    )


class VideoFrameReader:
    """Lector secuencial de frames RGB reutilizando un único buffer NumPy."""

    def __init__(self, video_path: Path) -> None:
        self.path = Path(video_path)
        self._cap: cv2.VideoCapture | None = None
        self._rgb_buf: np.ndarray | None = None
        self._next_pos: int = 0
        self.width: int = 0
        self.height: int = 0
        self.fps: float = 30.0
        self.frame_count: int = 0

    def open(self) -> Self:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {self.path}")
        self._cap = cap
        self._next_pos = 0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if (np.isfinite(fps) and 1.0 < fps <= 240.0) else 30.0
        self.frame_count = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
        return self

    def iter_rgb(
        self,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Itera `(indice_frame, rgb_uint8)` en `[start_frame, end_frame)`."""
        if self._cap is None:
            raise RuntimeError("VideoFrameReader no está abierto")
        if start_frame != self._next_pos:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
            self._next_pos = start_frame

        idx = start_frame
        while end_frame is None or idx < end_frame:
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                self._next_pos = -1
                break
            self._next_pos = idx + 1
            h, w = bgr.shape[:2]
            if self._rgb_buf is None or self._rgb_buf.shape != (h, w, 3):
                self._rgb_buf = np.empty((h, w, 3), dtype=np.uint8)
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=self._rgb_buf)
            yield idx, self._rgb_buf
            idx += 1

    def read_frame_rgb(self, frame_idx: int) -> np.ndarray | None:
        """Lee un frame concreto por índice devolviendo una copia RGB."""
        if self._cap is None:
            raise RuntimeError("VideoFrameReader no está abierto")
        target = max(0, int(frame_idx))
        if target != self._next_pos:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            self._next_pos = -1
            return None
        self._next_pos = target + 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()


class FramePrefetcher:
    """Decodifica `[start, end)` en un hilo aparte con una cola acotada (`depth` frames).

    OpenCV suelta el GIL al decodificar y convertir color, así que la lectura del siguiente
    frame ocurre en paralelo con el render del actual. Cada frame entregado es una copia propia
    (no se reutiliza el buffer), y el orden y contenido son idénticos a `VideoFrameReader`.
    """

    _END = object()

    def __init__(self, video_path: Path, start_frame: int, end_frame: int, *, depth: int = 4) -> None:
        self._path = Path(video_path)
        self._start = int(start_frame)
        self._end = int(end_frame)
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="curi-frame-prefetch", daemon=True)
        self._thread.start()

    def _put(self, item: object) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            with VideoFrameReader(self._path) as reader:
                for idx, rgb in reader.iter_rgb(self._start, self._end):
                    if not self._put((idx, rgb.copy())):
                        return
        except BaseException as exc:  # Se reenvía al hilo principal
            self._put(exc)
            return
        self._put(self._END)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        while True:
            item = self._queue.get()
            if item is self._END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(queue.Empty):
            while True:
                self._queue.get_nowait()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def extract_audio_mouth_envelope(
    video_path: Path,
    fps: float,
    frame_count: int,
    *,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Calcula una apertura bucal `[0..1]` por frame a partir de la pista de audio del video.

    Si no hay audio o falta `ffmpeg`, devuelve un array de ceros sin fallar.
    """
    out = np.zeros((max(0, frame_count),), dtype=np.float32)
    if frame_count <= 0:
        return out
    ffmpeg = _find_ffmpeg_tool("ffmpeg")
    if ffmpeg is None:
        return out

    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
        creationflags=_win_creationflags(),
    )
    if proc.returncode != 0 or not proc.stdout:
        return out

    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    if samples.size == 0:
        return out

    spf = sample_rate / max(1.0, fps)
    rms = np.zeros((frame_count,), dtype=np.float32)
    for i in range(frame_count):
        a = int(round(i * spf))
        b = min(samples.size, max(a + 1, int(round((i + 1) * spf))))
        if a >= samples.size:
            break
        seg = samples[a:b]
        rms[i] = float(np.sqrt(np.mean(seg * seg)))

    # Normalización robusta por percentiles (evita que un pico aislado aplane toda la voz).
    floor = float(np.percentile(rms, 20))
    peak = float(np.percentile(rms, 95))
    span = max(1e-4, peak - floor)
    norm = np.clip((rms - floor) / span, 0.0, 1.0)
    # Suavizado ligero de 3 frames (ataque rápido, caída suave) para lip-sync natural.
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    smooth = np.convolve(norm, kernel, mode="same").astype(np.float32)
    return np.clip(smooth, 0.0, 1.0)


def _remove_released_file(path: Path, *, timeout: float = 5.0) -> None:
    """Borra un archivo que otro proceso acaba de soltar.

    En Windows el archivo sigue «en uso» un momento después de morir ffmpeg (el sistema o el
    antivirus lo tienen abierto), así que se reintenta en vez de dejar el MP4 a medias.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                return
            time.sleep(0.05)
        except OSError:
            return


class FfmpegVideoWriter:
    """Codifica frames RGB24 a MP4 H.264 conservando opcionalmente el audio original."""

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        *,
        audio_source: Path | None = None,
        crf: int = 20,
    ) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.audio_source = Path(audio_source) if audio_source is not None else None
        self.crf = int(crf)
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_file: IO[bytes] | None = None
        self.frames_written: int = 0

    def open(self) -> Self:
        ffmpeg = require_ffmpeg()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if self.audio_source is not None:
            cmd.extend(["-i", str(self.audio_source), "-map", "0:v:0", "-map", "1:a?"])
        else:
            cmd.extend(["-map", "0:v:0"])

        # H.264 yuv420p exige dimensiones pares: rellena 1 px si alguna dimensión es impar.
        vf = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
        cmd.extend(
            [
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                str(self.crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
        )
        if self.audio_source is not None:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

        cmd.append(str(self.output_path))
        # stderr a un archivo temporal: un pipe sin leer podría bloquear ffmpeg si escribe mucho.
        self._stderr_file = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=self._stderr_file,
            creationflags=_win_creationflags(),
        )
        self.frames_written = 0
        return self

    def _stderr_text(self) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.seek(0)
            return self._stderr_file.read().decode("utf-8", errors="replace").strip()
        except (OSError, ValueError):
            return ""

    def _close_stderr(self) -> None:
        if self._stderr_file is not None:
            with contextlib.suppress(OSError):
                self._stderr_file.close()
            self._stderr_file = None

    def write_rgb(self, rgb: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FfmpegVideoWriter no está abierto")
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(
                f"Frame inválido {rgb.shape} {rgb.dtype}; se esperaba "
                f"({self.height}, {self.width}, 3) uint8."
            )
        # Se pasa el buffer tal cual (sin `.tobytes()`): una copia menos por frame.
        try:
            self._proc.stdin.write(np.ascontiguousarray(rgb).data)
        except BrokenPipeError as exc:
            proc = self._proc
            self._proc = None
            proc.wait()
            err = self._stderr_text()
            self._close_stderr()
            raise RuntimeError(f"ffmpeg se cerró al exportar {self.output_path.name}: {err}") from exc
        self.frames_written += 1

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        if proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
        rc = proc.wait()
        err = self._stderr_text()
        self._close_stderr()
        if rc != 0:
            raise RuntimeError(f"ffmpeg falló al exportar {self.output_path.name}: {err}")

    def abort(self) -> None:
        """Corta la codificación y borra el MP4 a medias (error o cancelación)."""
        proc = self._proc
        self._proc = None
        if proc is not None:
            # Primero matar: cerrar stdin antes haría que ffmpeg empezara a cerrar el MP4.
            with contextlib.suppress(OSError):
                proc.kill()
            if proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            with contextlib.suppress(Exception):
                proc.wait(timeout=10)
        self._close_stderr()
        _remove_released_file(self.output_path)

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()
