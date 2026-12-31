"""Ajustes comunes de las pruebas."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_config_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cada prueba guarda los ajustes del menú en su propia carpeta, nunca en la del usuario."""
    monkeypatch.setenv("CURITUBER_CONFIG_DIR", str(tmp_path_factory.mktemp("config")))
