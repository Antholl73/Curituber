"""Pantalla de error del menú: qué pasó y qué hacer, con el error original a mano.

Desde aquí se puede ver el error técnico completo (texto plano, fácil de seleccionar) o copiarlo
al portapapeles junto a una pregunta lista para pegar en una IA.
"""

from __future__ import annotations

from pathlib import Path

from curituber.app.friendly_errors import FriendlyError, text_for_ai
from curituber.app.tui import MenuItem, TerminalUI, copy_to_clipboard, menu_section, wrap_lines


def _short(path: Path) -> str:
    """Ruta con `~` en vez de la carpeta personal."""
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def error_box(ui: TerminalUI, report: FriendlyError, log: Path | None, note: str = "") -> list[str]:
    """Recuadro con el motivo, los pasos a seguir y dónde quedó el error original."""
    inner = ui.box_width() - 4
    reason = wrap_lines(report.reason, inner - 2)
    lines = [f"{ui.err('✗')} {reason[0]}", *(f"  {rest}" for rest in reason[1:])]
    lines.extend(("---", ui.bold("Qué puedes hacer:")))
    for hint in report.hints:
        wrapped = wrap_lines(hint, inner - 2)
        lines.extend([f"• {wrapped[0]}", *(f"  {rest}" for rest in wrapped[1:])])
    if log is not None:
        where = _short(log)  # Una ruta no tiene espacios: se parte a trozos para verla entera
        lines.extend(("---", ui.dim("Error original guardado en:")))
        lines.extend(ui.dim(where[i : i + inner]) for i in range(0, len(where), inner))
    if note:
        lines.append(note)
    return ui.render_box(report.title, lines)


def show_error(ui: TerminalUI, report: FriendlyError, log: Path | None) -> None:
    """Enseña el error; en una terminal deja ver o copiar el error original."""
    if not ui.interactive:
        ui.emit_lines(error_box(ui, report, log))
        return
    note = ""
    options = [
        MenuItem("copy", "Copiar el error para pasárselo a una IA", key="1"),
        MenuItem("show", "Ver el error original", key="2"),
        menu_section("---"),
        MenuItem("back", "Volver", key="0"),
    ]
    while True:
        choice, _ = ui.select(
            "",
            options,
            header_boxes=[error_box(ui, report, log, note)],
            cancel_value="back",
            footer="↑/↓ mover · Enter elegir · Esc volver",
        )
        if choice in (None, "back"):
            return
        if choice == "copy":
            ok, method = copy_to_clipboard(text_for_ai(report))
            if ok:
                note = ui.ok(f"✓ Copiado ({method}): pégalo en tu IA con Ctrl+V.")
            else:
                note = ui.warn("No se pudo copiar: usa «Ver el error original» y selecciónalo.")
        elif choice == "show":
            ui.clear()
            rule = "─" * min(ui.box_width(), 80)
            ui.emit_lines(
                [
                    ui.bold(f"Error original · {report.title}"),
                    rule,
                    *report.details.splitlines(),
                    rule,
                ]
            )
            ui.pause("Selecciona el texto para copiarlo · Enter para volver...")
