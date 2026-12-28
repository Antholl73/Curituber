"""Progreso de las tareas largas (importar personaje y generar video) en el menú y el CLI.

Una línea por fase con barra y tiempo restante (o reloj, si la fase no sabe cuánto le falta) y
Esc dos veces para cancelar. Solo usa la stdlib: no importa ONNX, OpenCV ni el pipeline pesado.
"""

from __future__ import annotations

from collections.abc import Callable
import sys
import threading
import time

from curituber.core.tasks import ProgressEvent

_BAR_FULL = "█"
_BAR_EMPTY = "░"
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def format_duration(seconds: float) -> str:
    """`45 s`, `3 min 10 s`, `1 h 05 min`."""
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s:02d} s" if m < 10 else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def progress_bar(fraction: float, width: int = 22) -> str:
    filled = int(round(max(0.0, min(1.0, fraction)) * width))
    return _BAR_FULL * filled + _BAR_EMPTY * (width - filled)


class StageProgressPrinter:
    """Recibe `ProgressEvent` y dibuja una línea por fase con barra, % y tiempo restante.

    - `inline=True` (terminal): la línea se reescribe en el sitio y, al cambiar de fase, queda
      un resumen `✓ [1/5] Máscaras ... · 4 min 12 s`.
    - `inline=False` (pruebas, logs, tuberías): una línea al empezar cada fase y cada 25 %.
    - Fases sin total (`ev.indeterminate`): en vez de barra, un indicador que gira y el tiempo
      que lleva la fase.
    """

    def __init__(
        self,
        write_line: Callable[[str], None],
        *,
        inline: bool,
        width: int = 78,
        indent: str = "  ",
    ) -> None:
        self._write_line = write_line
        self._inline = inline
        self._width = max(40, int(width))
        self._indent = indent
        self._phase_key: str | None = None
        self._phase_label = ""
        self._phase_tag = ""
        self._phase_t0 = 0.0
        self._last_bucket = -1
        self._line_open = False
        self._note = ""
        self._spin = 0
        self._lock = threading.Lock()

    def _eta(self, frac: float) -> str:
        elapsed = time.monotonic() - self._phase_t0
        if frac < 0.03 or elapsed < 3.0:
            return "calculando…"
        remaining = elapsed / frac * (1.0 - frac)
        return f"quedan ~{format_duration(remaining)}"

    def _emit_inline(self, text: str) -> None:
        text = text[: self._width]
        sys.stdout.write("\r\x1b[2K" + text)
        sys.stdout.flush()
        self._line_open = True

    def _close_line(self) -> None:
        if self._line_open:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._line_open = False

    def _finish_phase(self) -> None:
        if self._phase_key is None:
            return
        took = format_duration(time.monotonic() - self._phase_t0)
        summary = f"{self._indent}✓ {self._phase_tag} {self._phase_label} · {took}"
        if self._inline:
            self._emit_inline(summary)
            self._close_line()
        else:
            self._write_line(summary)

    def __call__(self, ev: ProgressEvent) -> None:
        with self._lock:
            if ev.phase_key != self._phase_key:
                self._finish_phase()
                self._phase_key = ev.phase_key
                self._phase_label = ev.label
                self._phase_tag = f"[{ev.phase_index}/{ev.phase_count}]"
                self._phase_t0 = time.monotonic()
                self._last_bucket = -1
                self._note = ""
            frac = ev.fraction
            pct = int(frac * 100)
            if ev.indeterminate:
                if self._inline:
                    self._spin = (self._spin + 1) % len(_SPINNER)
                    elapsed = format_duration(time.monotonic() - self._phase_t0)
                    tail = self._note or elapsed
                    line = f"{self._indent}{self._phase_tag} {self._phase_label}  {_SPINNER[self._spin]}  · {tail}"
                    self._emit_inline(line)
                elif self._last_bucket < 0:
                    self._last_bucket = 0
                    self._write_line(f"{self._indent}{self._phase_tag} {self._phase_label}...")
                return
            if self._inline:
                bar_w = 18 if self._width < 90 else 26
                # Un aviso (p. ej. «Esc otra vez para cancelar») ocupa el sitio del tiempo restante
                # para que nunca quede cortado por el ancho de la terminal.
                tail = self._note or self._eta(frac)
                line = (
                    f"{self._indent}{self._phase_tag} {self._phase_label}  "
                    f"{progress_bar(frac, bar_w)} {pct:3d} %  · {tail}"
                )
                self._emit_inline(line)
            else:
                bucket = pct // 25
                if bucket != self._last_bucket:
                    self._last_bucket = bucket
                    self._write_line(f"{self._indent}{self._phase_tag} {self._phase_label}: {pct} %")

    def set_note(self, note: str) -> None:
        """Texto corto al final de la línea (p. ej. «Esc otra vez para cancelar»)."""
        with self._lock:
            self._note = note

    def message(self, text: str) -> None:
        """Escribe un mensaje en su propia línea sin romper la barra."""
        with self._lock:
            if self._inline:
                self._close_line()
            self._write_line(text)

    def close(self, *, success: bool = True) -> None:
        with self._lock:
            if success:
                self._finish_phase()
            elif self._inline:
                self._close_line()
            self._phase_key = None


class EscCancelWatcher:
    """Hilo que vigila el teclado mientras se procesa: Esc dos veces (en 3 s) cancela.

    Va dentro de `TerminalUI.busy()` (terminal en modo cbreak). Ctrl+C sigue funcionando
    aparte (llega como `KeyboardInterrupt` al hilo principal).
    """

    def __init__(
        self,
        cancel_event: threading.Event,
        read_key: Callable[[float], str],
        *,
        on_first_press: Callable[[], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
    ) -> None:
        self._cancel = cancel_event
        self._read_key = read_key
        self._on_first = on_first_press
        self._on_cancel = on_cancel
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="curi-esc-cancel", daemon=True)

    def _run(self) -> None:
        armed_at = 0.0
        while not self._stop.is_set() and not self._cancel.is_set():
            try:
                key = self._read_key(0.2)
            except Exception:
                return
            if key != "ESC":
                continue
            now = time.monotonic()
            if armed_at and now - armed_at <= 3.0:
                self._cancel.set()
                if self._on_cancel is not None:
                    self._on_cancel()
                return
            armed_at = now
            if self._on_first is not None:
                self._on_first()

    def __enter__(self) -> EscCancelWatcher:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
