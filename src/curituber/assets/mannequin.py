"""Generador determinista de un maniquí humanoide riggeado en formato glTF (.glb)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pygltflib

from curituber.core.math3d import mat4_trs
from curituber.retarget.skeleton import CANONICAL_BONES, HUMANOID_PARENTS


def get_cache_dir(cache_dir: Path | None = None) -> Path:
    """Devuelve la ruta de caché local para avatares y maniquíes."""
    if cache_dir is not None:
        return cache_dir
    env_dir = os.environ.get("CURITUBER_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[3] / "cache"


# Posiciones globales en reposo (T-pose, metros, +Y arriba, +Z frente, +X izq. del avatar)
_JOINT_GLOBAL_POS: dict[str, tuple[float, float, float]] = {
    "hips": (0.0, 0.92, 0.0),
    "spine": (0.0, 1.08, 0.0),
    "chest": (0.0, 1.25, 0.0),
    "neck": (0.0, 1.42, 0.0),
    "head": (0.0, 1.54, 0.0),
    "jaw": (0.0, 1.51, 0.06),
    "eyeL": (0.045, 1.60, 0.095),
    "eyeR": (-0.045, 1.60, 0.095),
    "leftShoulder": (0.055, 1.365, 0.0),
    "leftUpperArm": (0.18, 1.355, 0.0),
    "leftLowerArm": (0.44, 1.355, 0.0),
    "leftHand": (0.68, 1.355, 0.0),
    "leftFingers": (0.76, 1.355, 0.0),
    "leftThumb": (0.70, 1.355, 0.042),
    "leftThumbTip": (0.725, 1.355, 0.062),
    "leftIndex": (0.76, 1.355, 0.030),
    "leftIndexTip": (0.798, 1.355, 0.030),
    "leftMiddle": (0.765, 1.355, 0.010),
    "leftMiddleTip": (0.806, 1.355, 0.010),
    "leftRing": (0.76, 1.355, -0.010),
    "leftRingTip": (0.798, 1.355, -0.010),
    "leftPinky": (0.755, 1.355, -0.030),
    "leftPinkyTip": (0.786, 1.355, -0.030),
    "rightShoulder": (-0.055, 1.365, 0.0),
    "rightUpperArm": (-0.18, 1.355, 0.0),
    "rightLowerArm": (-0.44, 1.355, 0.0),
    "rightHand": (-0.68, 1.355, 0.0),
    "rightFingers": (-0.76, 1.355, 0.0),
    "rightThumb": (-0.70, 1.355, 0.042),
    "rightThumbTip": (-0.725, 1.355, 0.062),
    "rightIndex": (-0.76, 1.355, 0.030),
    "rightIndexTip": (-0.798, 1.355, 0.030),
    "rightMiddle": (-0.765, 1.355, 0.010),
    "rightMiddleTip": (-0.806, 1.355, 0.010),
    "rightRing": (-0.76, 1.355, -0.010),
    "rightRingTip": (-0.798, 1.355, -0.010),
    "rightPinky": (-0.755, 1.355, -0.030),
    "rightPinkyTip": (-0.786, 1.355, -0.030),
    "leftUpperLeg": (0.10, 0.88, 0.0),
    "leftLowerLeg": (0.10, 0.48, 0.0),
    "leftFoot": (0.10, 0.07, 0.0),
    "rightUpperLeg": (-0.10, 0.88, 0.0),
    "rightLowerLeg": (-0.10, 0.48, 0.0),
    "rightFoot": (-0.10, 0.07, 0.0),
}


class _MeshBuilder:
    """Construye mallas prismáticas con normales planas, color y pesos de skinning."""

    def __init__(self, joint_index: dict[str, int]) -> None:
        self.joint_index = joint_index
        self.positions: list[np.ndarray] = []
        self.normals: list[np.ndarray] = []
        self.colors: list[np.ndarray] = []
        self.joints: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.indices: list[np.ndarray] = []
        self._vcount = 0

    def add_box(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        color_rgba: tuple[float, float, float, float],
        bone: str,
        blend_bone: str | None = None,
        blend_weight: float = 0.0,
    ) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        cx, cy, cz = center

        # 6 caras con sus 4 vértices en sentido antihorario visto desde fuera
        faces = [
            ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
            ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
            ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
            ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ]

        j0 = self.joint_index[bone]
        j1 = self.joint_index[blend_bone] if blend_bone is not None else 0
        w1 = float(np.clip(blend_weight, 0.0, 1.0)) if blend_bone is not None else 0.0
        w0 = 1.0 - w1

        for norm, quad in faces:
            base = self._vcount
            pts = np.array([[cx + x, cy + y, cz + z] for x, y, z in quad], dtype=np.float32)
            nrm = np.tile(np.array(norm, dtype=np.float32), (4, 1))
            col = np.tile(np.array(color_rgba, dtype=np.float32), (4, 1))
            jnt = np.tile(np.array([j0, j1, 0, 0], dtype=np.uint16), (4, 1))
            wgt = np.tile(np.array([w0, w1, 0.0, 0.0], dtype=np.float32), (4, 1))
            idx = np.array([base, base + 1, base + 2, base, base + 2, base + 3], dtype=np.uint32)

            self.positions.append(pts)
            self.normals.append(nrm)
            self.colors.append(col)
            self.joints.append(jnt)
            self.weights.append(wgt)
            self.indices.append(idx)
            self._vcount += 4

    def build_arrays(self) -> dict[str, np.ndarray]:
        return {
            "POSITION": np.concatenate(self.positions, axis=0),
            "NORMAL": np.concatenate(self.normals, axis=0),
            "COLOR_0": np.concatenate(self.colors, axis=0),
            "JOINTS_0": np.concatenate(self.joints, axis=0),
            "WEIGHTS_0": np.concatenate(self.weights, axis=0),
            "INDICES": np.concatenate(self.indices, axis=0),
        }


def _populate_mannequin_parts(mb: _MeshBuilder) -> None:
    # Paleta limpia con alto contraste entre frente (+Z), espalda (-Z) y lados.
    torso_col = (0.24, 0.52, 0.78, 1.0)
    pelvis_col = (0.18, 0.24, 0.34, 1.0)
    accent_front = (0.98, 0.76, 0.25, 1.0)
    accent_back = (0.92, 0.32, 0.36, 1.0)
    skin_col = (0.92, 0.80, 0.72, 1.0)
    limb_l = (0.28, 0.72, 0.85, 1.0)
    limb_r = (0.85, 0.45, 0.70, 1.0)
    leg_col = (0.20, 0.28, 0.40, 1.0)
    shoe_col = (0.14, 0.16, 0.20, 1.0)

    # Cadera + hebilla frontal y marcador trasero
    mb.add_box((0.0, 0.94, 0.0), (0.28, 0.14, 0.18), pelvis_col, "hips")
    mb.add_box((0.0, 0.94, 0.095), (0.10, 0.06, 0.025), accent_front, "hips")
    mb.add_box((0.0, 0.95, -0.095), (0.12, 0.05, 0.025), accent_back, "hips")

    # Columna y pecho + mochila/aleta trasera para distinguir giros 360°
    mb.add_box((0.0, 1.11, 0.0), (0.25, 0.18, 0.16), torso_col, "spine", "hips", 0.25)
    mb.add_box((0.0, 1.31, 0.0), (0.31, 0.22, 0.18), torso_col, "chest", "spine", 0.2)
    mb.add_box((0.0, 1.31, 0.095), (0.18, 0.09, 0.02), accent_front, "chest")
    mb.add_box((0.0, 1.31, -0.105), (0.16, 0.18, 0.05), accent_back, "chest")

    # Cuello, cabeza, ojos, nariz y mandíbula articulada
    mb.add_box((0.0, 1.46, 0.0), (0.09, 0.09, 0.09), skin_col, "neck")
    mb.add_box((0.0, 1.60, 0.0), (0.20, 0.21, 0.20), skin_col, "head")
    mb.add_box(
        (0.0, 1.63, -0.105), (0.21, 0.18, 0.04), (0.16, 0.18, 0.24, 1.0), "head"
    )  # nuca/pelo
    mb.add_box((0.0, 1.58, 0.108), (0.03, 0.04, 0.025), (0.86, 0.70, 0.60, 1.0), "head")  # nariz
    mb.add_box((0.045, 1.62, 0.102), (0.038, 0.032, 0.02), (0.10, 0.12, 0.16, 1.0), "eyeL")
    mb.add_box((-0.045, 1.62, 0.102), (0.038, 0.032, 0.02), (0.10, 0.12, 0.16, 1.0), "eyeR")
    mb.add_box((0.0, 1.525, 0.095), (0.09, 0.035, 0.045), (0.95, 0.42, 0.48, 1.0), "jaw")

    # Brazos y manos en T-pose (izq +X, der -X) con clavícula relajada al nivel del pecho
    for sign, side, col in ((1.0, "left", limb_l), (-1.0, "right", limb_r)):
        mb.add_box(
            (sign * 0.125, 1.358, 0.0),
            (0.13, 0.068, 0.11),
            torso_col,
            f"{side}Shoulder",
            "chest",
            0.35,
        )
        mb.add_box((sign * 0.31, 1.355, 0.0), (0.24, 0.085, 0.085), col, f"{side}UpperArm")
        mb.add_box((sign * 0.56, 1.355, 0.0), (0.22, 0.075, 0.075), col, f"{side}LowerArm")
        mb.add_box((sign * 0.72, 1.355, 0.0), (0.09, 0.045, 0.085), skin_col, f"{side}Hand")
        for fname, z_off, flen in (
            ("Index", 0.030, 0.074),
            ("Middle", 0.010, 0.080),
            ("Ring", -0.010, 0.074),
            ("Pinky", -0.030, 0.062),
        ):
            half = 0.5 * flen
            mb.add_box(
                (sign * (0.76 + 0.5 * half), 1.355, z_off),
                (half, 0.024, 0.016),
                accent_front,
                f"{side}{fname}",
            )
            mb.add_box(
                (sign * (0.76 + 1.5 * half), 1.355, z_off),
                (half, 0.020, 0.014),
                accent_front,
                f"{side}{fname}Tip",
            )
        mb.add_box((sign * 0.712, 1.355, 0.052), (0.028, 0.026, 0.024), skin_col, f"{side}Thumb")
        mb.add_box((sign * 0.738, 1.355, 0.068), (0.026, 0.022, 0.020), skin_col, f"{side}ThumbTip")

    # Piernas y pies (-Y, pie apuntando hacia +Z)
    for sign, side in ((1.0, "left"), (-1.0, "right")):
        mb.add_box((sign * 0.10, 0.68, 0.0), (0.105, 0.36, 0.105), leg_col, f"{side}UpperLeg")
        mb.add_box((sign * 0.10, 0.28, 0.0), (0.09, 0.36, 0.09), leg_col, f"{side}LowerLeg")
        mb.add_box((sign * 0.10, 0.045, 0.045), (0.10, 0.09, 0.19), shoe_col, f"{side}Foot")


def build_mannequin_glb(output_path: Path) -> Path:
    """Construye y guarda un maniquí humanoide estándar en formato .glb."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joint_names = list(CANONICAL_BONES)
    joint_index = {name: i for i, name in enumerate(joint_names)}

    mb = _MeshBuilder(joint_index)
    _populate_mannequin_parts(mb)
    arrays = mb.build_arrays()

    # Matrices inversas de bind (en reposo: traslación inversa de cada articulación)
    ibm = np.zeros((len(joint_names), 4, 4), dtype=np.float32)
    for idx, name in enumerate(joint_names):
        pos = np.array(_JOINT_GLOBAL_POS[name], dtype=np.float32)
        # glTF almacena matrices en column-major en el binario
        ibm[idx] = mat4_trs(translation=-pos).T

    blob_chunks: list[bytes] = []
    buffer_views: list[pygltflib.BufferView] = []
    accessors: list[pygltflib.Accessor] = []

    def _append_data(
        data: np.ndarray,
        acc_type: str,
        comp_type: int,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        raw = np.ascontiguousarray(data).tobytes()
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
        acc = pygltflib.Accessor(
            bufferView=bv_idx,
            componentType=comp_type,
            count=len(data),
            type=acc_type,
        )
        if with_minmax:
            acc.min = [float(v) for v in np.min(data, axis=0)]
            acc.max = [float(v) for v in np.max(data, axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = _append_data(
        arrays["POSITION"],
        pygltflib.VEC3,
        pygltflib.FLOAT,
        pygltflib.ARRAY_BUFFER,
        with_minmax=True,
    )
    nrm_acc = _append_data(
        arrays["NORMAL"], pygltflib.VEC3, pygltflib.FLOAT, pygltflib.ARRAY_BUFFER
    )
    col_acc = _append_data(
        arrays["COLOR_0"], pygltflib.VEC4, pygltflib.FLOAT, pygltflib.ARRAY_BUFFER
    )
    jnt_acc = _append_data(
        arrays["JOINTS_0"], pygltflib.VEC4, pygltflib.UNSIGNED_SHORT, pygltflib.ARRAY_BUFFER
    )
    wgt_acc = _append_data(
        arrays["WEIGHTS_0"], pygltflib.VEC4, pygltflib.FLOAT, pygltflib.ARRAY_BUFFER
    )
    idx_acc = _append_data(
        arrays["INDICES"], pygltflib.SCALAR, pygltflib.UNSIGNED_INT, pygltflib.ELEMENT_ARRAY_BUFFER
    )
    ibm_acc = _append_data(ibm, pygltflib.MAT4, pygltflib.FLOAT)

    # Nodos de jerarquía ósea (índice 0..N-1) + nodo malla raíz (N)
    nodes: list[pygltflib.Node] = []
    children_map: dict[int, list[int]] = {i: [] for i in range(len(joint_names))}
    for idx, name in enumerate(joint_names):
        parent_name = HUMANOID_PARENTS[name]
        if parent_name is not None:
            p_idx = joint_index[parent_name]
            children_map[p_idx].append(idx)
            px, py, pz = _JOINT_GLOBAL_POS[parent_name]
        else:
            px, py, pz = (0.0, 0.0, 0.0)
        gx, gy, gz = _JOINT_GLOBAL_POS[name]
        nodes.append(
            pygltflib.Node(
                name=name,
                translation=[float(gx - px), float(gy - py), float(gz - pz)],
                children=children_map[idx],
            )
        )

    mesh_node_idx = len(nodes)
    nodes.append(pygltflib.Node(name="CurituberMannequin", mesh=0, skin=0))

    blob = b"".join(blob_chunks)
    gltf = pygltflib.GLTF2(
        scene=0,
        scenes=[pygltflib.Scene(nodes=[0, mesh_node_idx])],
        nodes=nodes,
        meshes=[
            pygltflib.Mesh(
                name="MannequinMesh",
                primitives=[
                    pygltflib.Primitive(
                        attributes=pygltflib.Attributes(
                            POSITION=pos_acc,
                            NORMAL=nrm_acc,
                            COLOR_0=col_acc,
                            JOINTS_0=jnt_acc,
                            WEIGHTS_0=wgt_acc,
                        ),
                        indices=idx_acc,
                        material=0,
                    )
                ],
            )
        ],
        materials=[
            pygltflib.Material(
                name="MannequinMaterial",
                pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                    baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                    metallicFactor=0.05,
                    roughnessFactor=0.75,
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
    gltf.save_binary(str(output_path))
    return output_path


def ensure_default_mannequin(cache_dir: Path | None = None, force: bool = False) -> Path:
    """Genera el maniquí base en caché si aún no existe."""
    path = get_cache_dir(cache_dir) / "mannequin_v3.glb"
    if force or not path.exists() or path.stat().st_size == 0:
        build_mannequin_glb(path)
    return path
