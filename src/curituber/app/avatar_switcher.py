"""Cambio de avatares en vivo con descarga previa de memoria y carga bajo demanda."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import TYPE_CHECKING

from curituber.assets.mannequin import ensure_default_mannequin, get_cache_dir
from curituber.avatar.catalog import list_cached_avatars
from curituber.render.avatar_scene import SkinnedAvatarRenderer
from curituber.render.glb_loader import load_glb_avatar
from curituber.retarget.skeleton import DEFAULT_REST_DIRS, extract_finger_rest_dirs
from curituber.retarget.solver import HumanoidRetargeter

if TYPE_CHECKING:
    import moderngl


@dataclass(frozen=True)
class AvatarSlot:
    """Entrada seleccionable para cambio rápido en vivo."""

    slot: int
    label: str
    path: Path
    is_mannequin: bool = False


def live_switch_file(cache_dir: Path | None = None) -> Path:
    """Ruta del archivo de señalización para `curituber switch`."""
    return get_cache_dir(cache_dir) / "live_switch.cmd"


def request_live_switch(target: str, cache_dir: Path | None = None) -> Path:
    """Escribe de forma atómica el objetivo de cambio para una sesión activa."""
    clean = target.strip()
    if not clean:
        raise ValueError("El destino de cambio no puede estar vacío.")
    cmd_path = live_switch_file(cache_dir)
    cmd_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = cmd_path.with_suffix(".cmd.part")
    part_path.write_text(clean + "\n", encoding="utf-8")
    part_path.replace(cmd_path)
    return cmd_path


def consume_live_switch(cache_dir: Path | None = None) -> str | None:
    """Lee y borra una orden externa pendiente si existe (coste mínimo cuando no hay archivo)."""
    cmd_path = live_switch_file(cache_dir)
    if not cmd_path.exists():
        return None
    try:
        raw = cmd_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    finally:
        cmd_path.unlink(missing_ok=True)
    return raw or None


class AvatarRoster:
    """Lista ordenada de avatares disponibles en caché más el maniquí base (slot 0)."""

    def __init__(self, initial_path: Path, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir
        self._extra_path: Path | None = None
        self.current_path = initial_path.resolve()
        self._slots: list[AvatarSlot] = []
        self.refresh()

    @property
    def slots(self) -> list[AvatarSlot]:
        """Copia de los slots: 0 = maniquí, 1..N = caché, último = .glb externo."""
        return list(self._slots)

    def refresh(self) -> None:
        """Relee el caché y rehace la lista de slots (barato: solo metadatos)."""
        mannequin_path = ensure_default_mannequin(self._cache_dir).resolve()
        slots: list[AvatarSlot] = [
            AvatarSlot(slot=0, label="Maniquí base", path=mannequin_path, is_mannequin=True)
        ]
        cached = list_cached_avatars(self._cache_dir)
        known_paths = {mannequin_path}
        for idx, entry in enumerate(cached, start=1):
            resolved = entry.path.resolve()
            slots.append(AvatarSlot(slot=idx, label=entry.name, path=resolved))
            known_paths.add(resolved)

        probe = self._extra_path or self.current_path
        if probe not in known_paths and probe.is_file():
            self._extra_path = probe
            slots.append(AvatarSlot(slot=len(slots), label=probe.stem, path=probe))

        self._slots = slots

    def current_index(self) -> int:
        """Posición del avatar en uso dentro de la lista (0 si no está)."""
        for idx, slot in enumerate(self._slots):
            if slot.path == self.current_path:
                return idx
        return 0

    def current_slot(self) -> AvatarSlot:
        """Slot del avatar en uso."""
        return self._slots[self.current_index()]

    def select_cached_slot(self, slot_num: int) -> AvatarSlot | None:
        """Slot número `slot_num`, o None si no existe."""
        if 0 <= slot_num < len(self._slots):
            return self._slots[slot_num]
        return None

    def step(self, delta: int) -> AvatarSlot | None:
        """Avatar siguiente (`delta=1`) o anterior (`-1`), dando la vuelta."""
        self.refresh()
        if len(self._slots) <= 1:
            return None
        next_idx = (self.current_index() + delta) % len(self._slots)
        return self._slots[next_idx]

    def resolve_target(self, target: str) -> AvatarSlot | None:
        """Interpreta `curituber switch`: número, next/prev, maniquí, ruta o nombre."""
        self.refresh()
        clean = target.strip()
        if not clean:
            return None
        low = clean.lower()
        if low in {"next", "siguiente", "+"}:
            return self.step(1)
        if low in {"prev", "previous", "anterior", "-"}:
            return self.step(-1)
        if low in {"mannequin", "maniqui", "maniquí", "base"}:
            return self._slots[0]
        if clean.isdigit():
            return self.select_cached_slot(int(clean))

        candidate = Path(clean).expanduser()
        if candidate.is_file():
            resolved = candidate.resolve()
            for slot in self._slots:
                if slot.path == resolved:
                    return slot
            return AvatarSlot(slot=len(self._slots), label=resolved.stem, path=resolved)

        for slot in self._slots:
            if slot.label.lower() == low or slot.path.stem.lower() == low:
                return slot
        for slot in self._slots:
            if low in slot.label.lower() or low in slot.path.name.lower():
                return slot
        return None


def swap_avatar_renderer(
    render_ctx: moderngl.Context | None,
    target_path: Path,
    retargeter: HumanoidRetargeter,
    current_renderer: SkinnedAvatarRenderer | None,
) -> tuple[SkinnedAvatarRenderer | None, int]:
    """Descarga completamente el avatar previo antes de leer y subir el nuevo .glb."""
    if current_renderer is not None:
        current_renderer.release()
        current_renderer = None
    gc.collect()

    asset = load_glb_avatar(target_path)
    finger_dirs = extract_finger_rest_dirs(asset.canonical_names, asset.rest_translations)
    retargeter.set_rest_dirs({**DEFAULT_REST_DIRS, **finger_dirs})
    vertex_count = int(asset.positions.shape[0])
    next_renderer = SkinnedAvatarRenderer(render_ctx, asset) if render_ctx is not None else None
    del asset
    return next_renderer, vertex_count
