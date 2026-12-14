"""Cargador ligero de modelos .glb (glTF 2.0 con skinning) usando pygltflib."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pygltflib

from curituber.core.math3d import quat_identity
from curituber.retarget.skeleton import resolve_bone_name

_COMPONENT_DTYPE: dict[int, np.dtype] = {
    pygltflib.BYTE: np.dtype(np.int8),
    pygltflib.UNSIGNED_BYTE: np.dtype(np.uint8),
    pygltflib.SHORT: np.dtype(np.int16),
    pygltflib.UNSIGNED_SHORT: np.dtype(np.uint16),
    pygltflib.UNSIGNED_INT: np.dtype(np.uint32),
    pygltflib.FLOAT: np.dtype(np.float32),
}

_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


@dataclass(frozen=True)
class FaceRigMeta:
    """Presencia, caja 3D en reposo y paleta bucal guardadas en el .glb."""

    has_mouth: bool = True
    mouth_uv: tuple[float, float] | None = None
    mouth_radius_uv: tuple[float, float] | None = None
    # Caja 3D (cx, cy, rx, ry) en metros del espacio de reposo frontal para animación de boca en
    # GPU.
    mouth_box: tuple[float, float, float, float] | None = None
    chin_y: float = 1.45
    cavity_rgb: tuple[float, float, float] = (0.16, 0.05, 0.06)
    # Cajas 3D (cx, cy, rx, ry) de los ojos del personaje (izq = x > 0); None = no parpadea.
    eye_left_box: tuple[float, float, float, float] | None = None
    eye_right_box: tuple[float, float, float, float] | None = None

    @property
    def has_eyes(self) -> bool:
        return self.eye_left_box is not None or self.eye_right_box is not None

    @property
    def has_shader_face(self) -> bool:
        return bool(self.has_mouth and self.mouth_box is not None)


def _parse_face_rig_meta(gltf: pygltflib.GLTF2) -> FaceRigMeta:
    extras = (gltf.asset.extras if gltf.asset is not None else None) or {}
    info = extras.get("curituber") if isinstance(extras, dict) else None
    raw = info.get("face_features") if isinstance(info, dict) else None
    if not isinstance(raw, dict):
        return FaceRigMeta()

    def _pair(entry: dict, key: str) -> tuple[float, float] | None:
        val = entry.get(key)
        if isinstance(val, list) and len(val) == 2:
            return (float(val[0]), float(val[1]))
        return None

    def _quad(entry: dict, key: str) -> tuple[float, float, float, float] | None:
        val = entry.get(key)
        if isinstance(val, list) and len(val) == 4:
            return (float(val[0]), float(val[1]), float(val[2]), float(val[3]))
        return None

    def _rgb(
        entry: dict, key: str, default: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        val = entry.get(key)
        if isinstance(val, list) and len(val) == 3:
            return (float(val[0]), float(val[1]), float(val[2]))
        return default

    eyes = raw.get("eyes") or {}
    eye_l, eye_r = eyes.get("left") or {}, eyes.get("right") or {}

    mo = raw.get("mouth") or {}
    has_m = bool(mo.get("present", True))
    return FaceRigMeta(
        has_mouth=has_m,
        mouth_uv=_pair(mo, "center"),
        mouth_radius_uv=_pair(mo, "radius"),
        mouth_box=_quad(mo, "box_m") if has_m else None,
        chin_y=float(raw.get("chin_y_m", 1.45)),
        cavity_rgb=_rgb(raw, "cavity_rgb", (0.16, 0.05, 0.06)),
        eye_left_box=_quad(eye_l, "box_m") if eye_l.get("present", False) else None,
        eye_right_box=_quad(eye_r, "box_m") if eye_r.get("present", False) else None,
    )


@dataclass
class SkinnedAvatarAsset:
    """Datos listos en memoria de un avatar .glb con esqueleto."""

    positions: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    colors: np.ndarray  # (V, 4) float32
    uvs: np.ndarray  # (V, 2) float32
    joints: np.ndarray  # (V, 4) uint16
    weights: np.ndarray  # (V, 4) float32
    indices: np.ndarray  # (I,) uint32
    base_color: tuple[float, float, float, float]
    texture_rgba: np.ndarray | None  # (H, W, 4) uint8 o None
    joint_names: list[str]
    canonical_names: list[str | None]
    joint_parents: list[int]  # índice padre en [0..J-1] o -1 para raíz
    rest_translations: np.ndarray  # (J, 3) float32
    rest_rotations: np.ndarray  # (J, 4) float32 [x, y, z, w]
    rest_scales: np.ndarray  # (J, 3) float32
    inverse_bind_matrices: np.ndarray  # (J, 4, 4) float32 row-major
    face_rig: FaceRigMeta = field(default_factory=FaceRigMeta)


def _read_accessor(gltf: pygltflib.GLTF2, blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf.accessors[acc_idx]
    bv = gltf.bufferViews[acc.bufferView]
    dtype = _COMPONENT_DTYPE[acc.componentType]
    n_comp = _TYPE_COMPONENTS[acc.type]
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    elem_bytes = n_comp * dtype.itemsize
    stride = bv.byteStride or elem_bytes

    if stride == elem_bytes:
        raw = blob[offset : offset + acc.count * elem_bytes]
        arr = np.frombuffer(raw, dtype=dtype).reshape(
            (acc.count, n_comp) if n_comp > 1 else (acc.count,)
        )
    else:
        arr = np.empty((acc.count, n_comp) if n_comp > 1 else (acc.count,), dtype=dtype)
        for i in range(acc.count):
            start = offset + i * stride
            chunk = np.frombuffer(blob[start : start + elem_bytes], dtype=dtype)
            arr[i] = chunk if n_comp > 1 else chunk[0]

    if acc.normalized and np.issubdtype(dtype, np.integer):
        max_val = float(np.iinfo(dtype).max)
        arr = np.clip(arr.astype(np.float32) / max_val, 0.0, 1.0)
    return arr.copy()


def _extract_texture_rgba(
    gltf: pygltflib.GLTF2, blob: bytes, mat_idx: int | None
) -> tuple[tuple[float, float, float, float], np.ndarray | None]:
    if mat_idx is None or mat_idx >= len(gltf.materials):
        return (1.0, 1.0, 1.0, 1.0), None

    mat = gltf.materials[mat_idx]
    pbr = mat.pbrMetallicRoughness
    if pbr is None:
        return (1.0, 1.0, 1.0, 1.0), None

    factor = tuple(float(x) for x in (pbr.baseColorFactor or [1.0, 1.0, 1.0, 1.0]))
    if pbr.baseColorTexture is None:
        return (factor[0], factor[1], factor[2], factor[3]), None

    tex = gltf.textures[pbr.baseColorTexture.index]
    img_info = gltf.images[tex.source]
    if img_info.bufferView is None:
        return (factor[0], factor[1], factor[2], factor[3]), None

    bv = gltf.bufferViews[img_info.bufferView]
    offset = bv.byteOffset or 0
    raw = blob[offset : offset + bv.byteLength]
    pil_img = Image.open(io.BytesIO(raw)).convert("RGBA")
    return (factor[0], factor[1], factor[2], factor[3]), np.asarray(pil_img, dtype=np.uint8)


def load_glb_avatar(glb_path: Path) -> SkinnedAvatarAsset:
    """Carga un avatar .glb con malla skinned y jerarquía de huesos."""
    gltf = pygltflib.GLTF2.load_binary(str(glb_path))
    blob = gltf.binary_blob()
    if blob is None:
        raise ValueError(f"El archivo {glb_path} no contiene buffer binario glTF")

    mesh = gltf.meshes[0]
    prim = mesh.primitives[0]
    attrs = prim.attributes

    positions = _read_accessor(gltf, blob, attrs.POSITION).astype(np.float32)
    n_verts = len(positions)
    normals = (
        _read_accessor(gltf, blob, attrs.NORMAL).astype(np.float32)
        if attrs.NORMAL is not None
        else np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_verts, 1))
    )
    uvs = (
        _read_accessor(gltf, blob, attrs.TEXCOORD_0).astype(np.float32)
        if attrs.TEXCOORD_0 is not None
        else np.zeros((n_verts, 2), dtype=np.float32)
    )
    if attrs.COLOR_0 is not None:
        raw_col = _read_accessor(gltf, blob, attrs.COLOR_0).astype(np.float32)
        if raw_col.shape[1] == 3:
            colors = np.concatenate([raw_col, np.ones((n_verts, 1), dtype=np.float32)], axis=1)
        else:
            colors = raw_col
    else:
        colors = np.ones((n_verts, 4), dtype=np.float32)

    joints = (
        _read_accessor(gltf, blob, attrs.JOINTS_0).astype(np.uint16)
        if attrs.JOINTS_0 is not None
        else np.zeros((n_verts, 4), dtype=np.uint16)
    )
    weights = (
        _read_accessor(gltf, blob, attrs.WEIGHTS_0).astype(np.float32)
        if attrs.WEIGHTS_0 is not None
        else np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_verts, 1))
    )
    indices = (
        _read_accessor(gltf, blob, prim.indices).astype(np.uint32)
        if prim.indices is not None
        else np.arange(n_verts, dtype=np.uint32)
    )

    base_color, tex_rgba = _extract_texture_rgba(gltf, blob, prim.material)

    if not gltf.skins:
        raise ValueError(f"El archivo {glb_path} no contiene un esqueleto (Skin) glTF")
    skin = gltf.skins[0]
    joint_node_indices = list(skin.joints)
    node_to_joint = {node_idx: j_idx for j_idx, node_idx in enumerate(joint_node_indices)}

    parent_node: dict[int, int] = {}
    for p_idx, node in enumerate(gltf.nodes):
        for ch_idx in node.children or []:
            parent_node[ch_idx] = p_idx

    n_joints = len(joint_node_indices)
    joint_names: list[str] = []
    canonical_names: list[str | None] = []
    joint_parents: list[int] = []
    rest_translations = np.zeros((n_joints, 3), dtype=np.float32)
    rest_rotations = np.zeros((n_joints, 4), dtype=np.float32)
    rest_scales = np.ones((n_joints, 3), dtype=np.float32)

    for j_idx, node_idx in enumerate(joint_node_indices):
        node = gltf.nodes[node_idx]
        name = node.name or f"joint_{j_idx}"
        joint_names.append(name)
        canonical_names.append(resolve_bone_name(name))
        p_node = parent_node.get(node_idx)
        joint_parents.append(node_to_joint.get(p_node, -1) if p_node is not None else -1)

        if node.translation is not None:
            rest_translations[j_idx] = np.asarray(node.translation, dtype=np.float32)
        rest_rotations[j_idx] = (
            np.asarray(node.rotation, dtype=np.float32)
            if node.rotation is not None
            else quat_identity()
        )
        if node.scale is not None:
            rest_scales[j_idx] = np.asarray(node.scale, dtype=np.float32)

    if skin.inverseBindMatrices is not None:
        raw_ibm = _read_accessor(gltf, blob, skin.inverseBindMatrices).astype(np.float32)
        # glTF almacena MAT4 column-major; transponemos cada 4x4 a row-major NumPy.
        ibm = raw_ibm.reshape((n_joints, 4, 4)).swapaxes(-1, -2).copy()
    else:
        ibm = np.tile(np.eye(4, dtype=np.float32), (n_joints, 1, 1))

    return SkinnedAvatarAsset(
        positions=positions,
        normals=normals,
        colors=colors,
        uvs=uvs,
        joints=joints,
        weights=weights,
        indices=indices,
        base_color=base_color,
        texture_rgba=tex_rgba,
        joint_names=joint_names,
        canonical_names=canonical_names,
        joint_parents=joint_parents,
        rest_translations=rest_translations,
        rest_rotations=rest_rotations,
        rest_scales=rest_scales,
        inverse_bind_matrices=ibm,
        face_rig=_parse_face_rig_meta(gltf),
    )
