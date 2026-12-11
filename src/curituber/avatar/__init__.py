"""Conversor One-Shot Imagen -> Avatar 3D .glb riggeado para Curituber (Hito 3)."""

from curituber.avatar.catalog import (
    CachedAvatar,
    cache_summary,
    clear_avatar_cache,
    delete_cached_avatar,
    delete_manual_points,
    import_external_glb,
    list_cached_avatars,
)
from curituber.avatar.pipeline import (
    AvatarBuildResult,
    build_or_load_avatar,
    compute_avatar_cache_path,
    propose_points,
    store_points,
)

__all__ = [
    "AvatarBuildResult",
    "CachedAvatar",
    "build_or_load_avatar",
    "cache_summary",
    "clear_avatar_cache",
    "compute_avatar_cache_path",
    "delete_cached_avatar",
    "delete_manual_points",
    "import_external_glb",
    "list_cached_avatars",
    "propose_points",
    "store_points",
]
