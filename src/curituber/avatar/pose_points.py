"""Puntos del cuerpo marcados a mano: se guardan por imagen y mandan sobre la detección."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from curituber.assets.mannequin import get_cache_dir
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    POSE_LANDMARK_COUNT,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

# Confianza mínima para creer un punto (escala SimCC de RTMPose: ~0.2 ruido, >0.5 seguro).
MIN_CONFIDENCE = 0.30
CHIN_LANDMARK = 9  # Ranura libre en el layout de 33 puntos (RTMPose COCO-17 no la rellena)

# Nombre legible -> índice de pose. "izq/der" es el lado del personaje, no el de la imagen.
EDITABLE_POINTS: dict[str, int] = {
    "nariz": NOSE,
    "menton": CHIN_LANDMARK,
    "hombro izq": LEFT_SHOULDER,
    "hombro der": RIGHT_SHOULDER,
    "codo izq": LEFT_ELBOW,
    "codo der": RIGHT_ELBOW,
    "muneca izq": LEFT_WRIST,
    "muneca der": RIGHT_WRIST,
    "cadera izq": LEFT_HIP,
    "cadera der": RIGHT_HIP,
    "rodilla izq": LEFT_KNEE,
    "rodilla der": RIGHT_KNEE,
    "tobillo izq": LEFT_ANKLE,
    "tobillo der": RIGHT_ANKLE,
}

# Puntos de manos (11 por mano: base + punta en 4 dedos; base + medio + punta en pulgar).
HAND_POINT_MAP: dict[str, tuple[str, str, str]] = {
    "base pulgar izq": ("left", "Thumb", "base"),
    "medio pulgar izq": ("left", "Thumb", "mid"),
    "pulgar izq": ("left", "Thumb", "tip"),
    "base indice izq": ("left", "Index", "base"),
    "indice izq": ("left", "Index", "tip"),
    "base medio izq": ("left", "Middle", "base"),
    "medio izq": ("left", "Middle", "tip"),
    "base anular izq": ("left", "Ring", "base"),
    "anular izq": ("left", "Ring", "tip"),
    "base menique izq": ("left", "Pinky", "base"),
    "menique izq": ("left", "Pinky", "tip"),
    "base pulgar der": ("right", "Thumb", "base"),
    "medio pulgar der": ("right", "Thumb", "mid"),
    "pulgar der": ("right", "Thumb", "tip"),
    "base indice der": ("right", "Index", "base"),
    "indice der": ("right", "Index", "tip"),
    "base medio der": ("right", "Middle", "base"),
    "medio der": ("right", "Middle", "tip"),
    "base anular der": ("right", "Ring", "base"),
    "anular der": ("right", "Ring", "tip"),
    "base menique der": ("right", "Pinky", "base"),
    "menique der": ("right", "Pinky", "tip"),
}
HAND_EDITABLE_POINTS: tuple[str, ...] = tuple(HAND_POINT_MAP)

# Compatibilidad: mapa solo de puntas (clave -> (lado, dedo)).
FINGER_POINT_MAP: dict[str, tuple[str, str]] = {
    key: (side, fname) for key, (side, fname, role) in HAND_POINT_MAP.items() if role == "tip"
}
FINGER_EDITABLE_POINTS: tuple[str, ...] = tuple(FINGER_POINT_MAP)

# Punto facial opcional (editable en zoom Cara; None guardado = sin boca).
FACE_POINT_MAP: dict[str, str] = {
    "boca": "mouth",
}
FACE_EDITABLE_POINTS: tuple[str, ...] = tuple(FACE_POINT_MAP)

Box = tuple[float, float, float, float]
# Nombre -> (x, y) en [0..1] de la imagen original, o None si el punto no se ve.
ManualPoints = dict[str, tuple[float, float] | None]
# Guías por mano dentro del recorte frontal: lado -> dedo -> rol ("base"|"mid"|"tip") -> (u, v).
HandFingerGuides = dict[str, dict[str, tuple[float, float]]]
ManualHandGuides = dict[str, HandFingerGuides]


def points_path(image_path: Path, cache_dir: Path | None = None) -> Path:
    """Archivo de puntos de una imagen, identificado por su contenido."""
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()[:12]
    return get_cache_dir(cache_dir) / "points" / f"{digest}.json"


def load_points(path: Path) -> ManualPoints | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    loaded: ManualPoints = {
        name: None if raw.get(name) is None else (float(raw[name][0]), float(raw[name][1]))
        for name in EDITABLE_POINTS
    }
    for name in (*HAND_EDITABLE_POINTS, *FACE_EDITABLE_POINTS):
        if name in raw:
            val = raw[name]
            loaded[name] = None if val is None else (float(val[0]), float(val[1]))
    return loaded


def save_points(path: Path, points: ManualPoints) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(points, indent=1), encoding="utf-8")
    tmp.replace(path)


def to_manual(pose: np.ndarray | None, crop_box: Box) -> ManualPoints:
    """Pasa la pose detectada (en el recorte) a puntos editables sobre la imagen original."""
    x, y, w, h = crop_box
    if pose is None:
        return dict.fromkeys(EDITABLE_POINTS)
    return {
        name: (float(x + pose[i, 0] * w), float(y + pose[i, 1] * h))
        if pose[i, 2] >= MIN_CONFIDENCE
        else None
        for name, i in EDITABLE_POINTS.items()
    }


def apply_manual(pose: np.ndarray | None, crop_box: Box, manual: ManualPoints) -> np.ndarray:
    """Sustituye los puntos detectados por los marcados a mano (los ocultos se descartan)."""
    x, y, w, h = crop_box
    merged = (
        pose.copy()
        if pose is not None
        else np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    )
    for name, idx in EDITABLE_POINTS.items():
        point = manual.get(name)
        if point is None:
            merged[idx, 2] = 0.0
        else:
            merged[idx] = (
                np.clip((point[0] - x) / w, 0.0, 1.0),
                np.clip((point[1] - y) / h, 0.0, 1.0),
                1.0,
            )
    return merged


def hand_guides_in_crop(manual: ManualPoints | None, crop_box: Box) -> ManualHandGuides:
    """Convierte los puntos de manos (base/medio/punta) de la imagen original al recorte frontal."""
    out: ManualHandGuides = {"left": {}, "right": {}}
    if not manual:
        return out
    x, y, w, h = crop_box
    if w <= 1e-6 or h <= 1e-6:
        return out
    for key, (side, fname, role) in HAND_POINT_MAP.items():
        pt = manual.get(key)
        if pt is not None:
            uv = (
                float(np.clip((pt[0] - x) / w, 0.0, 1.0)),
                float(np.clip((pt[1] - y) / h, 0.0, 1.0)),
            )
            out[side].setdefault(fname, {})[role] = uv
    return out


def face_points_in_crop(
    manual: ManualPoints | None, crop_box: Box
) -> dict[str, tuple[float, float] | None]:
    """Convierte puntos faciales manuales al recorte frontal (`None` = ausente explícito)."""
    out: dict[str, tuple[float, float] | None] = {}
    if not manual:
        return out
    x, y, w, h = crop_box
    if w <= 1e-6 or h <= 1e-6:
        return out
    for key, fname in FACE_POINT_MAP.items():
        if key not in manual:
            continue
        pt = manual[key]
        out[fname] = (
            None
            if pt is None
            else (
                float(np.clip((pt[0] - x) / w, 0.0, 1.0)),
                float(np.clip((pt[1] - y) / h, 0.0, 1.0)),
            )
        )
    return out


def finger_tips_in_crop(
    manual: ManualPoints | None, crop_box: Box
) -> dict[str, dict[str, tuple[float, float]]]:
    """Convierte las puntas de dedos editadas a mano de la imagen original al recorte frontal."""
    guides = hand_guides_in_crop(manual, crop_box)
    return {
        side: {fname: roles["tip"] for fname, roles in fingers.items() if "tip" in roles}
        for side, fingers in guides.items()
    }
