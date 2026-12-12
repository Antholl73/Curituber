"""Catálogo ligero de avatares .glb y puntos guardados en caché (sin cargar ONNX ni OpenGL)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import shutil

from curituber.assets.mannequin import get_cache_dir
from curituber.avatar.glb_writer import is_skinned_glb, read_glb_info
from curituber.avatar.pose_points import points_path


_HASH_SUFFIX_RE = re.compile(r"_[0-9a-f]{12}$")


@dataclass(frozen=True)
class CachedAvatar:
    """Entrada resumida de un avatar .glb guardado en `cache/avatars/`."""

    path: Path
    name: str
    size_mb: float
    modified_ts: float
    vertices: int
    triangles: int
    is_full_body: bool | None
    pose_detected: bool | None
    view_count: int
    notes: tuple[str, ...]
    source_image: Path | None
    has_manual_points: bool
    finger_counts: tuple[int, int] = (0, 0)
    has_mouth: bool = True

    @property
    def source_exists(self) -> bool:
        return self.source_image is not None and self.source_image.is_file()


def avatars_dir(cache_dir: Path | None = None) -> Path:
    return get_cache_dir(cache_dir) / "avatars"


def _friendly_name(path: Path) -> str:
    return _HASH_SUFFIX_RE.sub("", path.stem) or path.stem


def _safe_stem(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw).strip("_")
    return cleaned[:32] or "avatar"


def inspect_cached_avatar(path: Path, cache_dir: Path | None = None) -> CachedAvatar:
    """Lee metadatos rápidos de un archivo .glb para mostrarlo en el catálogo."""
    stat = path.stat()
    info = read_glb_info(path)
    raw_src = info.get("source_image")
    src_path = Path(raw_src) if isinstance(raw_src, str) and raw_src else None
    has_pts = bool(src_path is not None and src_path.is_file() and points_path(src_path, cache_dir).exists())
    full_body = info.get("full_body")
    pose_ok = info.get("pose")
    raw_f = info.get("fingers")
    fingers = (int(raw_f[0]), int(raw_f[1])) if isinstance(raw_f, list) and len(raw_f) == 2 else (0, 0)
    raw_face = info.get("face_features")
    has_mouth = bool((raw_face.get("mouth") or {}).get("present", True)) if isinstance(raw_face, dict) else True
    return CachedAvatar(
        path=path,
        name=_friendly_name(path),
        size_mb=stat.st_size / (1024.0 * 1024.0),
        modified_ts=stat.st_mtime,
        vertices=int(info.get("vertices", 0)),
        triangles=int(info.get("triangles", 0)),
        is_full_body=bool(full_body) if full_body is not None else None,
        pose_detected=bool(pose_ok) if pose_ok is not None else None,
        view_count=int(info.get("views", 1)),
        notes=tuple(str(n) for n in (info.get("notes") or ())),
        source_image=src_path,
        has_manual_points=has_pts,
        finger_counts=fingers,
        has_mouth=has_mouth,
    )


def list_cached_avatars(cache_dir: Path | None = None) -> list[CachedAvatar]:
    """Lista los avatares .glb guardados en caché, del más reciente al más antiguo."""
    folder = avatars_dir(cache_dir)
    if not folder.is_dir():
        return []
    items = [inspect_cached_avatar(p, cache_dir) for p in folder.glob("*.glb") if p.is_file()]
    items.sort(key=lambda item: item.modified_ts, reverse=True)
    return items


def delete_cached_avatar(
    path: Path,
    *,
    delete_points: bool = False,
    cache_dir: Path | None = None,
) -> bool:
    """Elimina un avatar .glb del caché y opcionalmente sus puntos manuales asociados."""
    target = Path(path)
    if not target.is_file():
        return False
    if delete_points:
        info = read_glb_info(target)
        raw_src = info.get("source_image")
        if isinstance(raw_src, str) and raw_src and Path(raw_src).is_file():
            delete_manual_points(Path(raw_src), cache_dir)
    target.unlink()
    return True


def clear_avatar_cache(cache_dir: Path | None = None) -> int:
    """Elimina todos los archivos .glb de `cache/avatars/` y devuelve cuántos quitó."""
    folder = avatars_dir(cache_dir)
    if not folder.is_dir():
        return 0
    removed = 0
    for glb in folder.glob("*.glb"):
        if glb.is_file():
            glb.unlink()
            removed += 1
    return removed


def delete_manual_points(image_path: Path, cache_dir: Path | None = None) -> bool:
    """Elimina los puntos corregidos a mano de una imagen para volver a la pose automática."""
    pts = points_path(image_path, cache_dir)
    if not pts.is_file():
        return False
    pts.unlink()
    return True


def import_external_glb(
    glb_path: Path,
    *,
    name: str | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Valida un .glb riggeado externo y guarda una copia en `cache/avatars/`."""
    src = Path(glb_path)
    if not src.is_file():
        raise FileNotFoundError(f"No se encontró el modelo .glb: {src}")
    if not is_skinned_glb(src):
        raise ValueError(f"El archivo no es un modelo .glb válido con esqueleto (Skin): {src.name}")

    h = hashlib.sha256()
    with src.open("rb") as f:
        while chunk := f.read(1024 * 256):
            h.update(chunk)
    digest = h.hexdigest()[:12]
    stem = _safe_stem(name if name else src.stem)
    dest_dir = avatars_dir(cache_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{stem}_{digest}.glb"
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    return dest


def cache_summary(cache_dir: Path | None = None) -> tuple[int, float, int]:
    """Devuelve (cantidad_avatares, tamaño_total_mb, cantidad_archivos_de_puntos)."""
    root = get_cache_dir(cache_dir)
    av_dir = root / "avatars"
    pts_dir = root / "points"
    glbs = [p for p in av_dir.glob("*.glb") if p.is_file()] if av_dir.is_dir() else []
    pts = [p for p in pts_dir.glob("*.json") if p.is_file()] if pts_dir.is_dir() else []
    total_mb = sum(p.stat().st_size for p in glbs) / (1024.0 * 1024.0)
    return len(glbs), total_mb, len(pts)
