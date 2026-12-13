"""Exportador glTF 2.0 binario (.glb) con textura RGBA embebida y skinning humanoide."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
import pygltflib

from curituber.core.math3d import mat4_trs
from curituber.retarget.skeleton import CANONICAL_BONES, HUMANOID_PARENTS

if TYPE_CHECKING:
    from curituber.avatar.mesh_builder import RiggedCharacterMesh


_INFO_KEY = "curituber"


def _read_glb_json(path: Path) -> dict:
    """Lee solo el bloque JSON inicial de un .glb sin cargar en RAM la textura ni los vértices."""
    with path.open("rb") as f:
        header = f.read(20)
        if len(header) < 20:
            return {}
        magic, _version, _total_len, chunk_len, chunk_type = struct.unpack("<4sII I4s", header)
        if magic != b"glTF" or chunk_type != b"JSON":
            return {}
        raw_json = f.read(chunk_len)
    return json.loads(raw_json.decode("utf-8"))


def read_glb_info(path: Path) -> dict:
    """Metadatos guardados por `write_rigged_glb` ({} si el archivo no los trae)."""
    try:
        doc = _read_glb_json(path)
    except (OSError, ValueError, struct.error):
        return {}
    extras = (doc.get("asset") or {}).get("extras") or {}
    info = extras.get(_INFO_KEY)
    return info if isinstance(info, dict) else {}


def finger_counts_from_info(info: dict) -> tuple[int, int]:
    """Dedos con cápsula propia por mano `(izq, der)`; `(0, 0)` si el .glb no lo registra."""
    raw = info.get("fingers")
    return (int(raw[0]), int(raw[1])) if isinstance(raw, list) and len(raw) == 2 else (0, 0)


def has_mouth_from_info(info: dict) -> bool:
    """Si el avatar tiene boca animable (True en .glb antiguos que aún no lo guardaban)."""
    raw = info.get("face_features")
    if not isinstance(raw, dict):
        return True
    return bool((raw.get("mouth") or {}).get("present", True))


def is_skinned_glb(path: Path) -> bool:
    """Comprueba de forma ligera si un archivo es un .glb válido con al menos un esqueleto."""
    try:
        doc = _read_glb_json(path)
    except (OSError, ValueError, struct.error):
        return False
    return bool(doc.get("meshes") and doc.get("skins"))


def write_rigged_glb(
    mesh: RiggedCharacterMesh,
    atlas_rgba: np.ndarray,
    output_path: Path,
    *,
    info: dict | None = None,
) -> Path:
    """Empaqueta geometría, esqueleto canónico y atlas PNG en un .glb compatible con Render.

    `info` viaja en los metadatos del archivo y se recupera con `read_glb_info`.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joint_names = list(CANONICAL_BONES)
    joint_index = {name: i for i, name in enumerate(joint_names)}

    ibm = np.zeros((len(joint_names), 4, 4), dtype=np.float32)
    for idx, name in enumerate(joint_names):
        pos = np.array(mesh.joint_positions[name], dtype=np.float32)
        ibm[idx] = mat4_trs(translation=-pos).T

    blob_chunks: list[bytes] = []
    buffer_views: list[pygltflib.BufferView] = []
    accessors: list[pygltflib.Accessor] = []

    def _append_bytes(raw: bytes, target: int | None = None) -> int:
        offset = sum(len(c) for c in blob_chunks)
        pad = (4 - (offset % 4)) % 4
        if pad:
            blob_chunks.append(b"\x00" * pad)
            offset += pad
        blob_chunks.append(raw)
        bv_idx = len(buffer_views)
        buffer_views.append(
            pygltflib.BufferView(buffer=0, byteOffset=offset, byteLength=len(raw), target=target)
        )
        return bv_idx

    def _append_accessor(
        data: np.ndarray,
        acc_type: str,
        comp_type: int,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        arr = np.ascontiguousarray(data)
        bv_idx = _append_bytes(arr.tobytes(), target=target)
        acc = pygltflib.Accessor(
            bufferView=bv_idx,
            componentType=comp_type,
            count=len(arr),
            type=acc_type,
        )
        if with_minmax:
            acc.min = [float(v) for v in np.min(arr, axis=0)]
            acc.max = [float(v) for v in np.max(arr, axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = _append_accessor(
        mesh.positions.astype(np.float32),
        pygltflib.VEC3,
        pygltflib.FLOAT,
        pygltflib.ARRAY_BUFFER,
        with_minmax=True,
    )
    nrm_acc = _append_accessor(
        mesh.normals.astype(np.float32), pygltflib.VEC3, pygltflib.FLOAT, pygltflib.ARRAY_BUFFER
    )
    uv_acc = _append_accessor(
        mesh.uvs.astype(np.float32), pygltflib.VEC2, pygltflib.FLOAT, pygltflib.ARRAY_BUFFER
    )
    jnt_acc = _append_accessor(
        mesh.joints.astype(np.uint16),
        pygltflib.VEC4,
        pygltflib.UNSIGNED_SHORT,
        pygltflib.ARRAY_BUFFER,
    )
    wgt_acc = _append_accessor(
        mesh.weights.astype(np.float32), pygltflib.VEC4, pygltflib.FLOAT, pygltflib.ARRAY_BUFFER
    )
    idx_acc = _append_accessor(
        mesh.indices.astype(np.uint32),
        pygltflib.SCALAR,
        pygltflib.UNSIGNED_INT,
        pygltflib.ELEMENT_ARRAY_BUFFER,
    )
    ibm_acc = _append_accessor(ibm, pygltflib.MAT4, pygltflib.FLOAT)

    # Codificar atlas RGBA como PNG dentro del .glb (compatible directo con load_glb_avatar)
    png_buf = io.BytesIO()
    Image.fromarray(atlas_rgba, mode="RGBA").save(png_buf, format="PNG", optimize=True)
    img_bv = _append_bytes(png_buf.getvalue())

    nodes: list[pygltflib.Node] = []
    children_map: dict[int, list[int]] = {i: [] for i in range(len(joint_names))}
    for idx, name in enumerate(joint_names):
        p_name = HUMANOID_PARENTS[name]
        if p_name is not None:
            children_map[joint_index[p_name]].append(idx)
            px, py, pz = mesh.joint_positions[p_name]
        else:
            px, py, pz = (0.0, 0.0, 0.0)
        gx, gy, gz = mesh.joint_positions[name]
        nodes.append(
            pygltflib.Node(
                name=name,
                translation=[float(gx - px), float(gy - py), float(gz - pz)],
                children=children_map[idx],
            )
        )

    mesh_node_idx = len(nodes)
    nodes.append(pygltflib.Node(name="CurituberAvatar", mesh=0, skin=0))

    blob = b"".join(blob_chunks)
    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(extras={_INFO_KEY: info or {}}),
        scene=0,
        scenes=[pygltflib.Scene(nodes=[0, mesh_node_idx])],
        nodes=nodes,
        meshes=[
            pygltflib.Mesh(
                name="AvatarMesh",
                primitives=[
                    pygltflib.Primitive(
                        attributes=pygltflib.Attributes(
                            POSITION=pos_acc,
                            NORMAL=nrm_acc,
                            TEXCOORD_0=uv_acc,
                            JOINTS_0=jnt_acc,
                            WEIGHTS_0=wgt_acc,
                        ),
                        indices=idx_acc,
                        material=0,
                    )
                ],
            )
        ],
        samplers=[
            pygltflib.Sampler(
                magFilter=pygltflib.LINEAR,
                minFilter=pygltflib.LINEAR,
                wrapS=pygltflib.CLAMP_TO_EDGE,
                wrapT=pygltflib.CLAMP_TO_EDGE,
            )
        ],
        images=[pygltflib.Image(bufferView=img_bv, mimeType="image/png")],
        textures=[pygltflib.Texture(sampler=0, source=0)],
        materials=[
            pygltflib.Material(
                name="AvatarMaterial",
                alphaMode=pygltflib.MASK,
                alphaCutoff=0.1,
                doubleSided=False,
                pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                    baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                    baseColorTexture=pygltflib.TextureInfo(index=0),
                    metallicFactor=0.02,
                    roughnessFactor=0.82,
                ),
            )
        ],
        skins=[
            pygltflib.Skin(
                name="HumanoidSkin",
                inverseBindMatrices=ibm_acc,
                skeleton=0,
                joints=list(range(len(joint_names))),
            )
        ],
        buffers=[pygltflib.Buffer(byteLength=len(blob))],
        bufferViews=buffer_views,
        accessors=accessors,
    )
    gltf.set_binary_blob(blob)
    tmp_path = output_path.with_suffix(".glb.part")
    gltf.save_binary(str(tmp_path))
    tmp_path.replace(output_path)
    return output_path
