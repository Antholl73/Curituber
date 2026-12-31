"""Ajustes del menú guardados entre sesiones: un JSON pequeño en la carpeta de configuración.

- Linux: `$XDG_CONFIG_HOME/curituber/ajustes.json` (por defecto `~/.config/curituber/`).
- Windows: `%APPDATA%\\Curituber\\ajustes.json`.
- macOS: `~/Library/Application Support/Curituber/ajustes.json`.
- `CURITUBER_CONFIG_DIR` elige otra carpeta (las pruebas la usan para no tocar la real).

Solo se guardan los valores distintos del predeterminado: si una versión nueva mejora un
predeterminado, le llega a quien nunca cambió ese ajuste. Un archivo roto o un valor que ya no
sirve (una opción que desapareció, un avatar borrado) se ignora y queda el predeterminado.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

ENV_CONFIG_DIR = "CURITUBER_CONFIG_DIR"
PREFS_FILE = "ajustes.json"
PREFS_VERSION = 1


def _same(value: Any) -> Any:
    return value


@dataclass(frozen=True)
class Pref:
    """Cómo pasa un ajuste del JSON a la sesión (`load`) y de vuelta (`dump`).

    `load` devuelve el valor ya válido o lanza `ValueError`/`TypeError` para descartarlo.
    """

    load: Callable[[Any], Any]
    dump: Callable[[Any], Any] = _same


def _load_flag(raw: Any) -> bool:
    if not isinstance(raw, bool):
        raise TypeError("se esperaba sí/no")
    return raw


FLAG = Pref(load=_load_flag)


def choice_pref(options: tuple[Any, ...]) -> Pref:
    """Ajuste que solo admite uno de `options` (devuelve el valor de la tupla, no el del JSON)."""

    def load(raw: Any) -> Any:
        if not isinstance(raw, bool):  # True == 1: un sí/no no vale como número
            for opt in options:
                if raw == opt and isinstance(raw, str) == isinstance(opt, str):
                    return opt
        raise ValueError(f"opción desconocida: {raw!r}")

    return Pref(load=load)


def config_dir() -> Path:
    """Carpeta de configuración del usuario para Curituber."""
    env_dir = os.environ.get(ENV_CONFIG_DIR)
    if env_dir:
        return Path(env_dir)
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "Curituber"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Curituber"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "curituber"


def prefs_path() -> Path:
    return config_dir() / PREFS_FILE


def read_prefs(path: Path) -> dict[str, dict[str, Any]]:
    """Secciones guardadas en `path` (`{"live": {...}, ...}`); vacío si no hay o está roto."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        name: dict(section)
        for name, section in data.items()
        if name != "version" and isinstance(section, dict)
    }


def write_prefs(path: Path, sections: Mapping[str, Mapping[str, Any]]) -> None:
    """Escribe las secciones de una vez: un corte a medias no deja el archivo roto."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    payload = {"version": PREFS_VERSION, **sections}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def apply_prefs(target: object, saved: Mapping[str, Any], rules: Mapping[str, Pref]) -> None:
    """Copia en `target` los ajustes guardados que siguen siendo válidos."""
    for name, rule in rules.items():
        if name not in saved:
            continue
        try:
            value = rule.load(saved[name])
        except (TypeError, ValueError):
            continue  # Valor que ya no sirve: se queda el predeterminado
        setattr(target, name, value)


def dump_prefs(target: object, rules: Mapping[str, Pref]) -> dict[str, Any]:
    """Ajustes de `target` distintos del predeterminado, listos para JSON."""
    defaults = type(target)()
    out: dict[str, Any] = {}
    for name, rule in rules.items():
        value = rule.dump(getattr(target, name))
        if value != rule.dump(getattr(defaults, name)):
            out[name] = value
    return out
