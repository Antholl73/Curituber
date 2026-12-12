"""Extracción One-Shot de silueta (IS-Net), profundidad (Depth Anything V2) y pose (RTMPose)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from curituber.avatar.character_views import (
    CharacterView,
    CharacterViews,
    align_views,
    view_kind,
)
from curituber.avatar.face_features import detect_face_features
from curituber.avatar.hand_rig import detect_hand_fingers
from curituber.avatar.image_source import MAX_SHEET_DIM, load_reference_rgba
from curituber.avatar.landmarks import LEFT_ARM_LIMB, RIGHT_ARM_LIMB, infer_character_layout
from curituber.avatar.matting import (
    decontaminate_edges,
    flat_background_color,
    has_usable_alpha,
    prune_small_islands,
    repair_interior,
    segment_foreground_isnet,
)
from curituber.avatar.onnx_runner import run_once
from curituber.avatar.parts import L_ARM, R_ARM
from curituber.avatar.pose_points import (
    Box,
    CHIN_LANDMARK,
    HAND_POINT_MAP,
    ManualPoints,
    apply_manual,
    to_manual,
)
from curituber.avatar.reference_pose import bone_pixels, estimate_reference_pose
from curituber.avatar.side_profile import refine_chin_from_profiles
from curituber.avatar.view_sheet import Crop, find_figures

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class VisionExtraction:
    """Lo que se sabe de la imagen de referencia, ya sin modelos en memoria."""

    views: CharacterViews
    depth: np.ndarray  # (H, W) float32 [0..1] de la vista frontal (1 = más cerca de cámara)

    @property
    def rgba(self) -> np.ndarray:
        return self.views.front.rgba

    @property
    def alpha(self) -> np.ndarray:
        return self.views.front.alpha

    @property
    def pose_keypoints(self) -> np.ndarray | None:
        return self.views.front.pose_keypoints


@dataclass(frozen=True)
class _Reader:
    """Modelos y ajustes para interpretar cada figura de la imagen."""

    isnet_path: Path
    pose_path: Path
    force_matting: bool = False
    prefer_gpu: bool = True
    max_dim: int = 896

    def look(self, rgba: np.ndarray, crop: Crop | None = None) -> _Cutout:
        """Recorta una figura y detecta su pose."""
        rows, cols = crop or (slice(0, rgba.shape[0]), slice(0, rgba.shape[1]))
        figure = rgba[rows, cols]
        rgb = figure[:, :, :3]
        if not self.force_matting and has_usable_alpha(figure):
            alpha = prune_small_islands(figure[:, :, 3].astype(np.float32) / 255.0)
        else:
            alpha = segment_foreground_isnet(rgb, self.isnet_path, prefer_gpu=self.prefer_gpu)

        cut = np.dstack([rgb, np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)])
        cut, (x, y, w, h) = _tight_crop_and_resize(cut, max_dim=self.max_dim)
        soft = cut[:, :, 3].astype(np.float32) / 255.0
        full_h, full_w = rgba.shape[:2]
        fig_h, fig_w = figure.shape[:2]
        return _Cutout(
            rgb=cut[:, :, :3],
            alpha=soft,
            pose=estimate_reference_pose(cut[:, :, :3], soft, self.pose_path),
            # La caja se guarda siempre sobre la imagen completa, aunque sea una hoja.
            crop_box=(
                (cols.start + x * fig_w) / full_w,
                (rows.start + y * fig_h) / full_h,
                w * fig_w / full_w,
                h * fig_h / full_h,
            ),
            background=flat_background_color(rgb),
        )

    def look_all(self, image_path: Path) -> dict[str, _Cutout]:
        """Figuras por tipo de vista; una imagen normal solo tiene la frontal."""
        rgba = load_reference_rgba(image_path, max_dim=MAX_SHEET_DIM)
        found: dict[str, _Cutout] = {}
        for crop in find_figures(rgba):
            cut = self.look(rgba, crop)
            kind = view_kind(cut.pose, cut.alpha.shape)
            if kind is not None:
                found.setdefault(kind, cut)
        # Dos frentes no son dos vistas: pueden ser dos personajes en la misma imagen.
        if "front" in found and len(found) > 1:
            return found
        return {"front": self.look(load_reference_rgba(image_path))}


def estimate_depth_v2_small(
    rgb: np.ndarray,
    alpha: np.ndarray,
    depth_model_path: Path,
    *,
    prefer_gpu: bool = True,
    input_size: int = 518,
) -> np.ndarray:
    """Ejecuta `depth_anything_v2_vits.onnx` una vez, normaliza en el frente y libera sesión."""
    h, w = rgb.shape[:2]
    resized = np.asarray(
        Image.fromarray(rgb).resize((input_size, input_size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    normed = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = np.transpose(normed, (2, 0, 1))[None, ...]

    raw_depth = np.squeeze(run_once(depth_model_path, tensor, prefer_gpu=prefer_gpu)[0])
    raw_depth = raw_depth.astype(np.float32)

    depth_full = cv2.resize(raw_depth, (w, h), interpolation=cv2.INTER_CUBIC)
    fg = alpha >= 0.40
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.float32)

    fg_vals = depth_full[fg]
    lo = float(np.percentile(fg_vals, 3.0))
    hi = float(np.percentile(fg_vals, 98.0))
    span = max(1e-4, hi - lo)
    rel = np.clip((depth_full - lo) / span, 0.0, 1.0).astype(np.float32)
    rel = cv2.bilateralFilter(rel, d=7, sigmaColor=0.12, sigmaSpace=7.0)
    return np.where(alpha >= 0.10, rel, 0.0).astype(np.float32)


def _tight_crop_and_resize(
    rgba: np.ndarray,
    *,
    max_dim: int = 896,
    pad_frac: float = 0.05,
) -> tuple[np.ndarray, Box]:
    """Recorta al personaje y devuelve también la caja (x, y, ancho, alto) en [0..1]."""
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 64)
    h, w = alpha.shape
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("La imagen no contiene silueta visible tras segmentar el fondo.")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = max(8, int(max(x1 - x0, y1 - y0) * pad_frac))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)
    cropped = rgba[y0:y1, x0:x1]

    ch, cw = cropped.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(ch, cw)))
    if scale < 0.999:
        nw = max(32, int(round(cw * scale)))
        nh = max(32, int(round(ch * scale)))
        # Color y opacidad por separado: juntos, Pillow estropea el color de lo transparente.
        resized = [
            Image.fromarray(band).resize((nw, nh), Image.Resampling.LANCZOS)
            for band in (cropped[:, :, :3], cropped[:, :, 3])
        ]
        cropped = np.dstack([np.asarray(band, dtype=np.uint8) for band in resized])
    return cropped, (x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h)


@dataclass(frozen=True)
class _Cutout:
    """Figura recortada, antes de reparar su interior."""

    rgb: np.ndarray
    alpha: np.ndarray
    pose: np.ndarray | None
    crop_box: Box
    background: np.ndarray | None  # Color del fondo original si es liso

    def finished(self, manual: ManualPoints | None = None) -> CharacterView:
        """Aplica las correcciones a mano, repara el interior y limpia los bordes."""
        pose = self.pose
        if manual is not None:
            pose = apply_manual(pose, self.crop_box, manual)
        bones = bone_pixels(pose, self.alpha.shape)
        alpha = repair_interior(self.rgb, self.alpha, self.background, bones)
        rgb = decontaminate_edges(self.rgb, alpha, background=self.background)
        rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)])
        return CharacterView(rgba, alpha, pose, self.crop_box)


def detect_points(
    image_path: Path,
    *,
    isnet_path: Path,
    pose_path: Path,
    face_path: Path | None = None,
) -> ManualPoints:
    """Solo recorte y pose: puntos de partida (cuerpo, cara y dedos) para corregirlos a mano."""
    reader = _Reader(isnet_path, pose_path, prefer_gpu=False)
    figures = reader.look_all(image_path)
    front_cut = figures["front"]
    pose = front_cut.pose.copy() if front_cut.pose is not None else None
    extra_pts: ManualPoints = {}
    if pose is not None:
        views = align_views({k: cut.finished() for k, cut in figures.items()})
        layout = infer_character_layout(views.front.alpha, pose)
        if views.sides:
            layout = refine_chin_from_profiles(layout, views.front.alpha, views.sides)
        pose[CHIN_LANDMARK] = (layout.nose_xy[0], layout.chin_y, 1.0)
        bx, by, bw, bh = front_cut.crop_box

        face_feats = detect_face_features(
            views.front.rgba[:, :, :3],
            views.front.alpha,
            layout,
            pose_keypoints=pose,
            face_model_path=face_path if (face_path is not None and face_path.is_file()) else None,
        )
        box = face_feats.mouth
        extra_pts["boca"] = (
            (bx + box.center_uv[0] * bw, by + box.center_uv[1] * bh) if box.present else None
        )

        key_by_role = {
            (side, fname, role): key for key, (side, fname, role) in HAND_POINT_MAP.items()
        }
        for part, limb_name, side in (
            (L_ARM, LEFT_ARM_LIMB, "left"),
            (R_ARM, RIGHT_ARM_LIMB, "right"),
        ):
            if limb_name not in layout.limbs:
                continue
            found = detect_hand_fingers(views.front.alpha, layout, part)
            if found:
                for spec in found:
                    role_uvs = (
                        ("base", spec.base_uv),
                        ("mid", spec.mid_uv),
                        ("tip", spec.tip_uv),
                    )
                    for role, (u, v) in role_uvs:
                        key = key_by_role.get((side, spec.name, role))
                        if key is not None:
                            extra_pts[key] = (bx + u * bw, by + v * bh)
    manual = to_manual(pose, front_cut.crop_box)
    manual.update(extra_pts)
    return manual


def extract_reference_vision(
    image_path: Path,
    *,
    isnet_path: Path,
    depth_path: Path,
    pose_path: Path,
    manual_points: ManualPoints | None = None,
    force_matting: bool = False,
    prefer_gpu: bool = True,
    max_dim: int = 896,
) -> VisionExtraction:
    """Extrae recorte, pose y profundidad; si la imagen es una hoja, de todas sus vistas."""
    reader = _Reader(isnet_path, pose_path, force_matting, prefer_gpu, max_dim)
    figures = reader.look_all(image_path)
    front = figures.pop("front").finished(manual_points)
    others = {kind: cut.finished() for kind, cut in figures.items()}
    depth = estimate_depth_v2_small(
        front.rgba[:, :, :3], front.alpha, depth_path, prefer_gpu=prefer_gpu
    )
    return VisionExtraction(views=align_views({"front": front, **others}), depth=depth)
