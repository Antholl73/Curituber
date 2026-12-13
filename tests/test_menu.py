"""Pruebas unitarias para el catálogo de caché y el menú ligero en terminal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from curituber.app import menu_avatars, menu_setup
from curituber.app.menu import TerminalMenu, clean_user_path
from curituber.assets.mannequin import build_mannequin_glb
from curituber.avatar.catalog import (
    avatars_dir,
    cache_summary,
    clear_avatar_cache,
    delete_cached_avatar,
    delete_manual_points,
    import_external_glb,
    list_cached_avatars,
)
from curituber.avatar.glb_writer import is_skinned_glb, read_glb_info, write_rigged_glb
from curituber.avatar.mesh_builder import RiggedCharacterMesh
from curituber.avatar.pipeline import AvatarBuildResult, store_points
from curituber.avatar.pose_points import EDITABLE_POINTS
from curituber.core.types import RunStats
from curituber.retarget.skeleton import CANONICAL_BONES


def _write_dummy_avatar(
    glb_path: Path, *, source_image: Path | None = None, views: int = 1
) -> Path:
    mesh = RiggedCharacterMesh(
        positions=np.array([[0.0, 1.0, 0.0], [0.1, 1.0, 0.0], [0.0, 1.1, 0.0]], dtype=np.float32),
        normals=np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32),
        uvs=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        joints=np.zeros((3, 4), dtype=np.uint16),
        weights=np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32),
        indices=np.array([0, 1, 2], dtype=np.uint32),
        joint_positions={name: (0.0, 1.0, 0.0) for name in CANONICAL_BONES},
    )
    atlas = np.full((8, 16, 4), 255, dtype=np.uint8)
    info = {
        "views": views,
        "vertices": 3,
        "triangles": 1,
        "full_body": True,
        "pose": True,
        "notes": ["aviso de prueba"],
    }
    if source_image is not None:
        info["source_image"] = str(source_image)
    return write_rigged_glb(mesh, atlas, glb_path, info=info)


def test_clean_user_path_handles_quotes_uris_and_spaces() -> None:
    assert clean_user_path("") is None
    assert clean_user_path("   ") is None
    assert clean_user_path("'/tmp/mi personaje.png'") == Path("/tmp/mi personaje.png")
    assert clean_user_path('"/tmp/hero.glb"') == Path("/tmp/hero.glb")
    assert clean_user_path("file:///tmp/mi%20personaje.png") == Path("/tmp/mi personaje.png")
    assert clean_user_path(r"/tmp/mi\ foto.png") == Path("/tmp/mi foto.png")


def test_catalog_reads_imports_and_cleans_cached_avatars(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    src_img = tmp_path / "hero.png"
    Image.new("RGBA", (16, 16), (255, 0, 0, 255)).save(src_img)

    cached_glb = avatars_dir(cache_dir) / "hero_1234567890ab.glb"
    _write_dummy_avatar(cached_glb, source_image=src_img, views=4)
    assert is_skinned_glb(cached_glb) is True
    assert read_glb_info(cached_glb)["views"] == 4

    pts = dict.fromkeys(EDITABLE_POINTS, (0.5, 0.5))
    store_points(src_img, pts, cache_dir=cache_dir)

    items = list_cached_avatars(cache_dir)
    assert len(items) == 1
    assert items[0].name == "hero"
    assert items[0].view_count == 4
    assert items[0].has_manual_points is True
    assert items[0].source_exists is True
    assert items[0].notes == ("aviso de prueba",)

    # Importar un .glb externo válido y rechazar un archivo inválido
    ext_glb = build_mannequin_glb(tmp_path / "custom_rig.glb")
    imported = import_external_glb(ext_glb, name="mi_maniqui", cache_dir=cache_dir)
    assert imported.parent == avatars_dir(cache_dir)
    assert imported.name.startswith("mi_maniqui_")

    bad_file = tmp_path / "not_a_glb.glb"
    bad_file.write_bytes(b"basura")
    assert is_skinned_glb(bad_file) is False
    with pytest.raises(ValueError, match="esqueleto"):
        import_external_glb(bad_file, cache_dir=cache_dir)

    n_av, total_mb, n_pts = cache_summary(cache_dir)
    assert n_av == 2 and total_mb > 0.0 and n_pts == 1

    assert delete_cached_avatar(cached_glb, delete_points=True, cache_dir=cache_dir) is True
    assert (
        delete_manual_points(src_img, cache_dir=cache_dir) is False
    )  # Ya se borró junto al avatar
    assert clear_avatar_cache(cache_dir) == 1
    assert list_cached_avatars(cache_dir) == []


def test_terminal_menu_import_edit_delete_configure_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    src_img = tmp_path / "pj.png"
    Image.new("RGBA", (16, 16), (0, 200, 120, 255)).save(src_img)

    old_glb = avatars_dir(cache_dir) / "pj_aaaaaaaaaaaa.glb"
    new_glb = avatars_dir(cache_dir) / "pj_bbbbbbbbbbbb.glb"
    _write_dummy_avatar(old_glb, source_image=src_img, views=1)

    launched: list[dict] = []

    def fake_build(image_path: Path, **kwargs: object) -> AvatarBuildResult:
        _write_dummy_avatar(new_glb, source_image=image_path, views=2)
        return AvatarBuildResult(
            glb_path=new_glb,
            cached=False,
            elapsed_s=0.4,
            vertex_count=120,
            triangle_count=200,
            is_full_body=True,
            pose_detected=True,
            view_count=2,
            notes=("aviso simulado",),
        )

    def fake_run_avatar(**kwargs: object) -> RunStats:
        launched.append(dict(kwargs))
        return RunStats(
            frames=30,
            elapsed_s=1.0,
            avg_fps=30.0,
            avg_track_ms=12.0,
            peak_rss_mb=320.0,
            final_rss_mb=315.0,
        )

    monkeypatch.setattr(menu_avatars, "build_or_load_avatar", fake_build)
    monkeypatch.setattr("curituber.app.avatar_runner.run_avatar_loop", fake_run_avatar)
    monkeypatch.setattr(
        menu_avatars, "propose_points", lambda *a, **k: dict.fromkeys(EDITABLE_POINTS, (0.5, 0.5))
    )
    monkeypatch.setattr(
        "curituber.app.points_editor.edit_points", lambda img, pts: {**pts, "nariz": (0.5, 0.2)}
    )

    # Secuencia en el menú reorganizado:
    # - Opción 2 (Mis avatares) -> #1 (old_glb) -> [3] editar puntos -> reconstruir [s] -> eliminar old_glb [s] -> [0] volver
    # - Opción 5 (Configurar) -> [2] cambiar fondo (transparent->green), [3] PIP (sí->no), Enter volver
    # - Opción 1 (Iniciar avatar en vivo con el modelo activo new_glb)
    # - Opción 2 (Mis avatares) -> #1 (new_glb) -> [6] eliminar -> [s] confirmar -> [n] no borrar puntos -> [0] volver
    # - Opción 0 (salir)
    answers = iter(
        [
            "2",
            "1",
            "3",
            "s",
            "s",
            "0",
            "5",
            "2",
            "3",
            "",
            "1",
            "2",
            "1",
            "6",
            "s",
            "n",
            "0",
            "0",
        ]
    )
    lines: list[str] = []
    menu = TerminalMenu(
        cache_dir=cache_dir,
        input_fn=lambda _: next(answers),
        output_fn=lines.append,
    )
    assert menu.run() == 0

    assert not old_glb.exists()
    assert not new_glb.exists()
    assert len(launched) == 1
    assert launched[0]["glb_path"] == new_glb
    assert launched[0]["bg_mode"] == "green"
    assert launched[0]["show_cam"] is False
    assert any("aviso simulado" in line for line in lines)


def test_menu_arrow_navigation_boxes_and_ai_prompt_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curituber.app.ai_prompts import AI_SHEET_PROMPTS
    from curituber.app.tui import TerminalUI, visible_width

    # 1) Los recuadros Unicode mantienen exactamente el mismo ancho visible en todas las filas.
    ui = TerminalUI(input_fn=lambda _: "", output_fn=lambda _: None)
    box = ui.render_box(
        "Título", ["Fila corta", "---", "Fila muy larga " * 8], width=64, footer="Pie"
    )
    assert all(visible_width(line) == 64 for line in box)

    # 2) Navegación real con flechas saltando automáticamente las cabeceras de sección:
    #    - 4x DOWN -> [5] Configurar (live->avatars->import->prompts->config), ENTER
    #      -> DOWN (encuadre->fondo) -> RIGHT cambia fondo (transparent->green), ESC vuelve
    #    - 1x UP -> [4] Prompts para hojas IA, ENTER -> DOWN (prompt español), ENTER copia, ESC vuelve
    #    - ESC sale del menú
    copied: list[str] = []
    monkeypatch.setattr(
        menu_setup, "copy_to_clipboard", lambda txt: (copied.append(txt) or True, "wl-copy")
    )

    keys = iter(
        [
            "DOWN",
            "DOWN",
            "DOWN",
            "DOWN",
            "ENTER",
            "DOWN",
            "RIGHT",
            "ESC",
            "UP",
            "ENTER",
            "DOWN",
            "ENTER",
            "ESC",
            "ESC",
        ]
    )
    lines: list[str] = []
    menu = TerminalMenu(
        cache_dir=tmp_path / "cache",
        output_fn=lines.append,
        key_fn=lambda: next(keys),
    )
    assert menu.run() == 0
    assert menu.settings.bg_mode == "green"
    assert copied == [AI_SHEET_PROMPTS[1].text]
    assert any("Prompt copiado al portapapeles (wl-copy)" in line for line in lines)
    assert any("╭─" in line for line in lines)
    assert any("MIS AVATARES" in line for line in lines)


def test_menu_stays_lightweight_without_loading_heavy_backends() -> None:
    import subprocess
    import sys

    code = (
        "import sys; from curituber.app.menu import run_menu;"
        "run_menu(input_fn=lambda _: '0', output_fn=lambda _: None);"
        "heavy = {'onnxruntime', 'mediapipe', 'moderngl', 'glfw', 'cv2', 'curituber.avatar.builder'};"
        "sys.exit(', '.join(sorted(heavy & set(sys.modules))) or 0)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
