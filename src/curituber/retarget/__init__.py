"""Motor de retargeting 3D (landmarks de cámara -> esqueleto humanoide)."""

from curituber.retarget.skeleton import (
    CANONICAL_BONES,
    HUMANOID_PARENTS,
    resolve_bone_name,
)
from curituber.retarget.solver import HumanoidRetargeter, RetargetConfig

__all__ = [
    "CANONICAL_BONES",
    "HUMANOID_PARENTS",
    "HumanoidRetargeter",
    "RetargetConfig",
    "resolve_bone_name",
]
