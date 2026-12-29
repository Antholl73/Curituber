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
    recover_flat_bg_attached,
    repair_interior,
    segment_foreground_isnet,
)
from curituber.avatar.onnx_runner import run_once
from curituber.avatar.parts import L_ARM, R_ARM
from curituber.avatar.pose_points import (
    CHIN_LANDMARK,
    HAND_POINT_MAP,
    SIZE_SUFFIX,
    Box,
    ManualPoints,
    apply_manual,
    to_manual,
)
from curituber.avatar.reference_pose import (
    bone_pixels,
    estimate_reference_pose,
    head_box,
    limb_segments,
)
from curituber.avatar.side_profile import refine_chin_from_profiles
from curituber.avatar.view_sheet import Crop, find_figures

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Solape mínimo entre la silueta del frente y la de una espalda reflejada (espaldas reales:
# 0,76–0,99; perfiles: 0,33–0,62), para no tomar por espalda una vista de 3/4.
_MIRROR_MATCH = 0.70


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


def _fg_aspect(alpha: np.ndarray) -> float:
    mask = alpha >= 0.35
    ys, xs = np.nonzero(mask)
    if len(xs) < 8:
        return 1.0
    w = float(xs.max() - xs.min() + 1)
    h = float(ys.max() - ys.min() + 1)
    return w / max(1.0, h)


def _front_face_score(cut: _Cutout) -> float:
    """Puntuación más alta en la vista frontal real (ojos/pico/rostro vs espalda lisa)."""
    h = cut.alpha.shape[0]
    upper = cut.alpha[: max(2, int(0.55 * h))] >= 0.35
    rgb_u = cut.rgb[: upper.shape[0]].astype(np.float32)
    if np.any(upper):
        gray = 0.299 * rgb_u[:, :, 0] + 0.587 * rgb_u[:, :, 1] + 0.114 * rgb_u[:, :, 2]
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        detail = float(np.mean(np.hypot(gx, gy)[upper])) + 0.5 * float(np.std(rgb_u[upper]))
    else:
        detail = 0.0
    pose_conf = 0.0
    if cut.pose is not None:
        pose_conf = float(cut.pose[[0, 1, 2, 5, 6, 11, 12], 2].mean())
    return detail + 45.0 * pose_conf


def _silhouette(alpha: np.ndarray, height: int = 160) -> np.ndarray:
    """Silueta recortada a su caja y llevada a una altura fija sin deformarla."""
    mask = (alpha >= 0.35).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((height, 1), dtype=bool)
    mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    width = max(1, round(mask.shape[1] * height / mask.shape[0]))
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA) >= 128


def _mirror_overlap(front: np.ndarray, other: np.ndarray) -> float:
    """Cuánto coincide la silueta del frente con la de otra figura reflejada (1 = idénticas).

    Una espalda es el frente visto en espejo; un perfil o una vista de 3/4 sale más estrecha.
    """
    a, b = _silhouette(front), _silhouette(other)[:, ::-1]
    width = max(a.shape[1], b.shape[1])
    placed = np.zeros((2, a.shape[0], width), dtype=bool)
    for layer, mask in zip(placed, (a, b)):
        left = (width - mask.shape[1]) // 2
        layer[:, left : left + mask.shape[1]] = mask
    return float((placed[0] & placed[1]).sum() / max(1, (placed[0] | placed[1]).sum()))


def _profile_faces_left(cut: _Cutout) -> bool:
    """True si un perfil lateral mira hacia la izquierda de la imagen (costado izq visible)."""
    alpha = cut.alpha >= 0.35
    h, w = alpha.shape
    ys, xs = np.nonzero(alpha)
    if len(xs) < 16:
        return True
    y_min, y_max = int(ys.min()), int(ys.max())
    span = max(8, y_max - y_min)
    lower_mask = alpha & (np.arange(h)[:, None] >= y_min + int(0.55 * span))
    lower_xs = np.nonzero(lower_mask)[1]
    spine_x = float(np.median(lower_xs if len(lower_xs) else xs))

    upper_y1 = min(h, y_min + int(0.45 * span))
    upper_xs = np.nonzero(alpha[y_min:upper_y1])[1]
    if len(upper_xs) < 8:
        return True
    reach_left = spine_x - float(upper_xs.min())
    reach_right = float(upper_xs.max()) - spine_x
    asym = (reach_left - reach_right) / max(1.0, float(xs.max() - xs.min()))

    rgb_u = cut.rgb[y_min:upper_y1].astype(np.float32)
    col_u = np.arange(w)[None, :]
    l_mask = alpha[y_min:upper_y1] & (col_u < spine_x)
    r_mask = alpha[y_min:upper_y1] & (col_u > spine_x)
    l_lum = float(np.mean(rgb_u[l_mask])) if np.any(l_mask) else 0.0
    r_lum = float(np.mean(rgb_u[r_mask])) if np.any(r_mask) else 0.0
    lum_diff = (l_lum - r_lum) / 255.0
    return (asym + 0.35 * lum_diff) >= 0.0


def _classify_sheet_cuts(cuts: list[_Cutout]) -> dict[str, _Cutout]:
    """Asigna front/back/left/right a las figuras de una hoja combinando pose y silueta."""
    if len(cuts) < 2:
        return {}
    kinds = [view_kind(cut.pose, cut.alpha.shape) for cut in cuts]
    front_idxs = [i for i, k in enumerate(kinds) if k == "front"]
    if not front_idxs:
        return {}

    front_scores = {i: _front_face_score(cuts[i]) for i in front_idxs}
    front_i = max(front_idxs, key=lambda i: front_scores[i])
    best_front_score = front_scores[front_i]

    resolved: list[str | None] = list(kinds)
    # Si RTMPose confundió una espalda estilizada con otro "front", reclasificarla si tiene
    # claramente menos detalle facial que el frente real.
    has_other_views = any(k in ("back", "left", "right") for k in kinds) or len(cuts) >= 3
    if "back" not in resolved and has_other_views:
        for i in front_idxs:
            if i == front_i:
                continue
            if front_scores[i] < 0.72 * best_front_score:
                resolved[i] = "back"

    front_asp = _fg_aspect(cuts[front_i].alpha)
    has_back_or_profile = ("back" in resolved) or any(
        i != front_i and _fg_aspect(cuts[i].alpha) < 0.78 * front_asp for i in range(len(cuts))
    )
    if has_back_or_profile:
        for i, cut in enumerate(cuts):
            if resolved[i] is not None:
                continue
            asp = _fg_aspect(cut.alpha)
            if asp >= 0.78 * front_asp and "back" not in resolved:
                resolved[i] = "back"
            elif asp < 0.78 * front_asp:
                resolved[i] = "left" if _profile_faces_left(cut) else "right"

        # Si quedaron dos perfiles sin resolver hacia el mismo lado, desempatar por orden o
        # contraste.
        side_idxs = [i for i, k in enumerate(resolved) if k in ("left", "right")]
        if len(side_idxs) == 2 and resolved[side_idxs[0]] == resolved[side_idxs[1]]:
            a, b = side_idxs
            resolved[a], resolved[b] = (
                ("left", "right") if _profile_faces_left(cuts[a]) else ("right", "left")
            )

    # En espaldas con mucho detalle (armaduras, robots) RTMPose ve cara en la nuca y la da por
    # frente, con los hombros como de frente. Si la hoja tiene perfiles y ninguna espalda, el otro
    # "frente" cuya silueta es la del frente en espejo es la espalda, en vez de perderse. El frente
    # sigue siendo el primero de la hoja, como antes.
    fronts = [i for i, k in enumerate(resolved) if k == "front"]
    if "back" not in resolved and any(k in ("left", "right") for k in resolved) and len(fronts) > 1:
        overlap = {i: _mirror_overlap(cuts[fronts[0]].alpha, cuts[i].alpha) for i in fronts[1:]}
        best = max(overlap, key=overlap.__getitem__)
        if overlap[best] >= _MIRROR_MATCH:
            resolved[best] = "back"

    found: dict[str, _Cutout] = {}
    for cut, kind in zip(cuts, resolved):
        if kind is not None:
            found.setdefault(kind, cut)
    return found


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
        bg = flat_background_color(rgb)  # None si el fondo no es liso
        if not self.force_matting and has_usable_alpha(figure):
            alpha = prune_small_islands(figure[:, :, 3].astype(np.float32) / 255.0)
        else:
            alpha = segment_foreground_isnet(rgb, self.isnet_path, prefer_gpu=self.prefer_gpu)
            alpha = recover_flat_bg_attached(rgb, alpha, bg)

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
            background=bg,
        )

    def look_all(self, image_path: Path) -> dict[str, _Cutout]:
        """Figuras por tipo de vista; una imagen normal solo tiene la frontal."""
        return self.look_sheet(image_path)[0]

    def look_sheet(self, image_path: Path) -> tuple[dict[str, _Cutout], list[_Cutout]]:
        """Como `look_all`, pero devuelve también cada figura separada de la hoja (si hubo varias).

        Así quien necesite la primera figura de una hoja sin clasificar no repite IS-Net y pose.
        """
        rgba = load_reference_rgba(image_path, max_dim=MAX_SHEET_DIM)
        crops = find_figures(rgba)
        cuts: list[_Cutout] = []
        if len(crops) >= 2:
            cuts = [self.look(rgba, crop) for crop in crops]
            found = _classify_sheet_cuts(cuts)
            # Dos frentes idénticos sin espalda/perfiles no son vistas: pueden ser dos personas.
            if "front" in found and len(found) > 1:
                return found, cuts
        return {"front": self.look(load_reference_rgba(image_path))}, cuts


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
    resized = (
        np.asarray(
            Image.fromarray(rgb).resize((input_size, input_size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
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
        head = head_box(pose, self.alpha.shape)
        limbs = limb_segments(pose, self.alpha.shape)
        alpha = repair_interior(
            self.rgb, self.alpha, self.background, bones, head=head, limbs=limbs
        )
        rgb = decontaminate_edges(self.rgb, alpha, background=self.background)
        rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)])
        return CharacterView(rgba, alpha, pose, self.crop_box)


_BOX_FIGURE: dict[str, tuple[float, float]] = {
    "nariz": (0.50, 0.11),
    "menton": (0.50, 0.17),
    "hombro izq": (0.64, 0.24),
    "hombro der": (0.36, 0.24),
    "codo izq": (0.76, 0.38),
    "codo der": (0.24, 0.38),
    "muneca izq": (0.85, 0.50),
    "muneca der": (0.15, 0.50),
    "cadera izq": (0.59, 0.52),
    "cadera der": (0.41, 0.52),
    "rodilla izq": (0.60, 0.72),
    "rodilla der": (0.40, 0.72),
    "tobillo izq": (0.60, 0.93),
    "tobillo der": (0.40, 0.93),
}


def _fallback_in_crop(crop_box: Box) -> ManualPoints:
    bx, by, bw, bh = crop_box
    return {
        name: (float(np.clip(bx + fx * bw, 0.0, 1.0)), float(np.clip(by + fy * bh, 0.0, 1.0)))
        for name, (fx, fy) in _BOX_FIGURE.items()
    }


def detect_points(
    image_path: Path,
    *,
    isnet_path: Path,
    pose_path: Path,
    face_path: Path | None = None,
) -> ManualPoints:
    """Solo recorte y pose: puntos de partida (cuerpo, cara y dedos) para corregirlos a mano."""
    reader = _Reader(isnet_path, pose_path, prefer_gpu=False)
    figures, sheet_cuts = reader.look_sheet(image_path)
    front_cut = figures["front"]

    # Hoja cuyas vistas no se pudieron clasificar: si la primera figura (la de la izquierda)
    # tiene una pose al menos igual de fiable, los puntos se proponen sobre ella.
    if len(figures) == 1 and sheet_cuts:
        left_cut = sheet_cuts[0]
        if front_cut.pose is None or (
            left_cut.pose is not None
            and float(left_cut.pose[:, 2].mean()) >= float(front_cut.pose[:, 2].mean())
        ):
            front_cut = left_cut
    pose = front_cut.pose.copy() if front_cut.pose is not None else None

    extra_pts: ManualPoints = {}
    if pose is not None:
        # Cada vista se termina una sola vez (la frontal puede ser la figura elegida arriba).
        views = align_views(
            {k: (front_cut if k == "front" else cut).finished() for k, cut in figures.items()}
        )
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
        for name, box in (
            ("ojo izq", face_feats.eyes.left),
            ("ojo der", face_feats.eyes.right),
            ("boca", face_feats.mouth),
        ):
            extra_pts[name] = (
                (bx + box.center_uv[0] * bw, by + box.center_uv[1] * bh) if box.present else None
            )
            if box.present:
                extra_pts[f"{name}{SIZE_SUFFIX}"] = (box.radius_uv[0] * bw, box.radius_uv[1] * bh)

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
    core_keys = ("nariz", "hombro izq", "hombro der", "cadera izq", "cadera der")
    if sum(manual.get(k) is not None for k in core_keys) < 3:
        fallback = _fallback_in_crop(front_cut.crop_box)
        for k, pt in fallback.items():
            if manual.get(k) is None:
                manual[k] = pt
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
