"""Alineación espacial 3D -> píxeles con la cabeza como referencia invariante de proporción."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from curituber.core.math3d import look_at_mat4, mat4_trs, perspective_mat4
from curituber.core.topology import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.render.glb_loader import SkinnedAvatarAsset
from curituber.video.contracts import CharacterTrack, SwapMode

_CONF_TH = 0.25
_RULER_CONF = 0.36
_FACE_CONF = 0.45
# Cámara teleobjetivo en Z=36: evita distorsión de perspectiva y recortes en primerísimos planos.
_CAM_FOV_DEG = 8.0
_CAM_Z = 36.0
_HEAD_EXTRA_MARGIN = 1.18


@dataclass(frozen=True)
class AvatarMetrics:
    """Medidas reales en metros del avatar en reposo para encajarlo 1:1 en el video."""

    bottom_y: float
    top_y: float
    hips_y: float
    shoulders_y: float
    head_y: float
    face_center_y: float
    shoulders_width: float
    upper_arm_len: float = 0.25
    forearm_len: float = 0.22
    thigh_len: float = 0.38
    shin_len: float = 0.35
    head_width: float = 0.20
    eye_dist: float = 0.070

    @property
    def height(self) -> float:
        return max(0.25, self.top_y - self.bottom_y)

    @property
    def torso_height(self) -> float:
        return max(0.12, self.shoulders_y - self.hips_y)

    @property
    def hips_to_face(self) -> float:
        return max(0.22, self.face_center_y - self.hips_y)

    @property
    def neck_to_face(self) -> float:
        return max(0.10, self.face_center_y - self.shoulders_y)

    @property
    def head_height(self) -> float:
        return max(0.14, self.top_y - self.head_y)

    # Referencias acotadas a proporciones humanas para modo `body` (así un avatar chibi cabezón
    # no se encoge entero al medir una cabeza humana normal en el video).
    @property
    def ref_eye_dist(self) -> float:
        return float(np.clip(self.eye_dist, 0.055, 0.095))

    @property
    def ref_head_width(self) -> float:
        return float(np.clip(self.head_width, 0.15, 0.23))

    @property
    def ref_head_height(self) -> float:
        return float(np.clip(self.head_height, 0.22, 0.32))


def _avg_bone_len(
    by_name: dict[str, np.ndarray],
    pairs: tuple[tuple[str, str], ...],
    default: float,
    min_valid: float = 0.08,
) -> float:
    lengths: list[float] = []
    for a, b in pairs:
        if a in by_name and b in by_name:
            d = float(np.linalg.norm(by_name[b] - by_name[a]))
            if d >= min_valid:
                lengths.append(d)
    return float(np.mean(lengths)) if lengths else default


def measure_avatar_metrics(asset: SkinnedAvatarAsset) -> AvatarMetrics:
    """Mide alturas, ancho real de hombros, extremidades, cabeza y ojos desde el `.glb`."""
    ys = asset.positions[:, 1]
    bottom_y = float(ys.min()) if ys.size else 0.0
    top_y = float(ys.max()) if ys.size else 1.72
    height = max(0.25, top_y - bottom_y)

    n = len(asset.joint_names)
    world_pos = np.zeros((n, 3), dtype=np.float32)
    for j in range(n):
        p = asset.joint_parents[j]
        local_t = asset.rest_translations[j]
        world_pos[j] = local_t if p < 0 else (world_pos[p] + local_t)

    by_name = {
        cname: world_pos[j]
        for j, cname in enumerate(asset.canonical_names)
        if cname is not None
    }

    hips_y = float(by_name["hips"][1]) if "hips" in by_name else bottom_y + 0.52 * height

    if "leftUpperArm" in by_name and "rightUpperArm" in by_name:
        la, ra = by_name["leftUpperArm"], by_name["rightUpperArm"]
        shoulders_y = 0.5 * (float(la[1]) + float(ra[1]))
        sh_w = float(abs(la[0] - ra[0]))
        shoulders_width = sh_w if sh_w > 0.18 else 0.36
    elif "leftShoulder" in by_name and "rightShoulder" in by_name:
        ls, rs = by_name["leftShoulder"], by_name["rightShoulder"]
        shoulders_y = 0.5 * (float(ls[1]) + float(rs[1]))
        sh_w = float(abs(ls[0] - rs[0]))
        shoulders_width = sh_w if sh_w > 0.18 else 0.36
    elif "chest" in by_name:
        shoulders_y = float(by_name["chest"][1]) + 0.08 * height
        shoulders_width = 0.36
    else:
        shoulders_y = bottom_y + 0.80 * height
        shoulders_width = 0.36

    head_y = float(by_name["head"][1]) if "head" in by_name else bottom_y + 0.85 * height
    upper_arm_len = _avg_bone_len(
        by_name, (("leftUpperArm", "leftLowerArm"), ("rightUpperArm", "rightLowerArm")), 0.25
    )
    forearm_len = _avg_bone_len(
        by_name, (("leftLowerArm", "leftHand"), ("rightLowerArm", "rightHand")), 0.22
    )
    thigh_len = _avg_bone_len(
        by_name, (("leftUpperLeg", "leftLowerLeg"), ("rightUpperLeg", "rightLowerLeg")), 0.38
    )
    shin_len = _avg_bone_len(
        by_name, (("leftLowerLeg", "leftFoot"), ("rightLowerLeg", "rightFoot")), 0.35
    )

    fr = asset.face_rig
    eye_ys = [box[1] for box in (fr.eye_left_box, fr.eye_right_box) if box is not None]
    if eye_ys and fr.mouth_box is not None:
        face_center_y = 0.5 * (float(np.mean(eye_ys)) + float(fr.mouth_box[1]))
    elif eye_ys:
        face_center_y = float(np.mean(eye_ys)) - 0.12 * max(0.14, top_y - head_y)
    else:
        face_center_y = head_y + 0.42 * max(0.12, top_y - head_y)

    head_h = max(0.14, top_y - head_y)
    face_band = (ys >= head_y + 0.15 * head_h) & (ys <= top_y - 0.15 * head_h)
    if np.any(face_band):
        fx = asset.positions[face_band, 0]
        raw_hw = float(np.percentile(fx, 92) - np.percentile(fx, 8))
        head_width = float(np.clip(raw_hw, 0.15, 0.55))
    else:
        head_width = float(np.clip(0.75 * head_h, 0.16, 0.42))

    if fr.eye_left_box is not None and fr.eye_right_box is not None:
        raw_ed = abs(float(fr.eye_left_box[0]) - float(fr.eye_right_box[0]))
        eye_dist = float(np.clip(raw_ed, 0.045, 0.25))
    else:
        eye_dist = float(np.clip(0.38 * head_width, 0.055, 0.16))

    return AvatarMetrics(
        bottom_y=bottom_y,
        top_y=top_y,
        hips_y=hips_y,
        shoulders_y=shoulders_y,
        head_y=head_y,
        face_center_y=face_center_y,
        shoulders_width=shoulders_width,
        upper_arm_len=upper_arm_len,
        forearm_len=forearm_len,
        thigh_len=thigh_len,
        shin_len=shin_len,
        head_width=head_width,
        eye_dist=eye_dist,
    )


def make_video_camera(width: int, height: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Devuelve `(view, proj, vis_w, vis_h)` para el plano `z = 0` mapeado al video."""
    aspect = float(width) / max(1.0, float(height))
    eye = np.array([0.0, 0.0, _CAM_Z], dtype=np.float32)
    target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    view = look_at_mat4(eye, target, up)
    proj = perspective_mat4(_CAM_FOV_DEG, aspect, 0.5, 160.0)
    vis_h = 2.0 * _CAM_Z * math.tan(math.radians(_CAM_FOV_DEG) * 0.5)
    vis_w = vis_h * aspect
    return view, proj, vis_w, vis_h


def _norm_to_world_xy(u: float, v: float, vis_w: float, vis_h: float) -> tuple[float, float]:
    return (u - 0.5) * vis_w, (0.5 - v) * vis_h


def _in_frame(pt: np.ndarray, margin: float = 0.03) -> bool:
    return margin <= float(pt[0]) <= (1.0 - margin) and margin <= float(pt[1]) <= (1.0 - margin)


def _dist_world(p1: np.ndarray, p2: np.ndarray, vis_w: float, vis_h: float) -> float:
    return math.hypot((float(p2[0]) - float(p1[0])) * vis_w, (float(p2[1]) - float(p1[1])) * vis_h)


def _weighted_quantile(values: list[tuple[float, float]], q: float) -> float:
    pairs = sorted(values, key=lambda item: item[0])
    total_w = sum(w for _, w in pairs)
    if total_w <= 1e-6:
        return pairs[len(pairs) // 2][0]
    target = float(np.clip(q, 0.0, 1.0)) * total_w
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= target:
            return val
    return pairs[-1][0]


def _scale_bounds(metrics: AvatarMetrics, vis_h: float) -> tuple[float, float]:
    """Límites de escala invariantes a la cámara (de figura lejana a primerísimo plano facial)."""
    unit = vis_h / metrics.height
    return 0.12 * unit, 10.0 * unit


def _face_anchor_uv(pose_2d: np.ndarray) -> tuple[float, float, float] | None:
    """Devuelve `(u, v, confianza)` del centro facial (nariz + ojos), o None si no se ve la cara."""
    nose = pose_2d[NOSE]
    le, re = pose_2d[LEFT_EYE], pose_2d[RIGHT_EYE]
    lear, rear = pose_2d[LEFT_EAR], pose_2d[RIGHT_EAR]
    pts: list[tuple[float, float, float]] = []
    if float(nose[2]) >= _CONF_TH:
        pts.append((float(nose[0]), float(nose[1]), 2.0 * float(nose[2])))
    for eye in (le, re):
        if float(eye[2]) >= _CONF_TH:
            pts.append((float(eye[0]), float(eye[1]), 1.2 * float(eye[2])))
    if not pts:
        for ear in (lear, rear):
            if float(ear[2]) >= _CONF_TH:
                pts.append((float(ear[0]), float(ear[1]), float(ear[2])))
    if not pts:
        return None
    w_sum = sum(p[2] for p in pts)
    u = sum(p[0] * p[2] for p in pts) / w_sum
    v = sum(p[1] * p[2] for p in pts) / w_sum
    conf = float(max(nose[2], le[2], re[2], lear[2], rear[2]))
    return u, v, conf


def _head_skull_anchor_uv(pose_2d: np.ndarray) -> tuple[float, float, float] | None:
    """Centro del cráneo para modo `head`: evita que en perfil la cabeza 3D se salga por la nariz."""
    face_uv = _face_anchor_uv(pose_2d)
    lear, rear = pose_2d[LEFT_EAR], pose_2d[RIGHT_EAR]
    has_l = float(lear[2]) >= 0.30
    has_r = float(rear[2]) >= 0.30

    if has_l and has_r:
        ear_u = 0.5 * (float(lear[0]) + float(rear[0]))
        ear_v = 0.5 * (float(lear[1]) + float(rear[1]))
        ear_c = float(min(lear[2], rear[2]))
        if face_uv is None:
            return ear_u, ear_v, ear_c
        # Mezclar centro de orejas (cráneo) con centro facial para cubrir frente, 3/4 y espalda.
        return 0.55 * face_uv[0] + 0.45 * ear_u, 0.65 * face_uv[1] + 0.35 * ear_v, max(face_uv[2], ear_c)

    if (has_l or has_r) and face_uv is not None:
        vis_ear = lear if (has_l and (not has_r or float(lear[2]) >= float(rear[2]))) else rear
        if float(vis_ear[2]) >= 0.38:
            # Perfil lateral: la oreja visible marca el centro del cráneo y la nariz el frente.
            return (
                0.42 * face_uv[0] + 0.58 * float(vis_ear[0]),
                0.58 * face_uv[1] + 0.42 * float(vis_ear[1]),
                max(face_uv[2], float(vis_ear[2])),
            )

    return face_uv


def _has_coherent_face_eyes(pose_2d: np.ndarray, vis_w: float, vis_h: float) -> bool:
    """True si nariz y ojos tienen geometría facial consistente (cubre anime/capas con conf >= 0.25)."""
    nose, le, re = pose_2d[NOSE], pose_2d[LEFT_EYE], pose_2d[RIGHT_EYE]
    if float(nose[2]) < 0.25 or float(le[2]) < 0.25 or float(re[2]) < 0.25:
        return False
    eye_dx = (float(le[0]) - float(re[0])) * vis_w
    eye_dy = (float(le[1]) - float(re[1])) * vis_h
    eye_dist = math.hypot(eye_dx, eye_dy)
    if eye_dist < 0.014 * vis_h or abs(eye_dy) > 0.75 * eye_dist:
        return False
    eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
    eye_mid_y = 0.5 * (float(le[1]) + float(re[1]))
    nose_drop = (float(nose[1]) - eye_mid_y) * vis_h
    nose_off = abs((float(nose[0]) - eye_mid_x) * vis_w)
    return (-0.30 * eye_dist <= nose_drop <= 1.85 * eye_dist) and (nose_off <= 1.25 * eye_dist)


def _estimate_head_reference_scale(
    pose_2d: np.ndarray,
    metrics: AvatarMetrics,
    vis_w: float,
    vis_h: float,
    *,
    use_avatar_head_exact: bool = False,
) -> tuple[float | None, float]:
    """Calcula `(escala_por_cabeza, peso)` usando ojos, orejas y nariz→oreja.

    La cabeza es rígida (no se encoge al agacharse ni desaparece en primeros planos). Al combinar
    ojos/orejas (máximos de frente y espalda) con nariz→oreja (máximo en perfil 3/4 o 90°),
    se obtiene una escala fiable en cualquier ángulo.
    """
    le, re = pose_2d[LEFT_EYE], pose_2d[RIGHT_EYE]
    lear, rear = pose_2d[LEFT_EAR], pose_2d[RIGHT_EAR]
    nose = pose_2d[NOSE]
    min_sc, max_sc = _scale_bounds(metrics, vis_h)
    coherent_face = _has_coherent_face_eyes(pose_2d, vis_w, vis_h)
    eye_th = 0.25 if coherent_face else _FACE_CONF

    eye_ref = metrics.eye_dist if use_avatar_head_exact else metrics.ref_eye_dist
    hw_ref = metrics.head_width if use_avatar_head_exact else metrics.ref_head_width
    hh_ref = metrics.head_height if use_avatar_head_exact else metrics.ref_head_height

    cands: list[tuple[float, float]] = []

    # 1. Separación entre ojos (precisión ~1-3 % cuando no están superpuestos en perfil puro).
    if float(le[2]) >= eye_th and float(re[2]) >= eye_th and _in_frame(le, 0.01) and _in_frame(re, 0.01):
        eye_w = _dist_world(le, re, vis_w, vis_h)
        if eye_w > 0.014 * vis_h:
            sc = eye_w / eye_ref
            if min_sc <= sc <= max_sc:
                cands.append((sc, 3.0 * max(0.55 if coherent_face else 0.0, float(min(le[2], re[2])))))

    # 2. Separación entre orejas (muy estable de frente, 3/4 y espalda).
    ear_th = 0.28 if coherent_face else 0.38
    if float(lear[2]) >= ear_th and float(rear[2]) >= ear_th and _in_frame(lear, 0.01) and _in_frame(rear, 0.01):
        ear_w = _dist_world(lear, rear, vis_w, vis_h)
        if ear_w > 0.032 * vis_h:
            sc = ear_w / hw_ref
            if min_sc <= sc <= max_sc:
                cands.append((sc, 2.6 * float(min(lear[2], rear[2]))))

    # 3. Nariz -> oreja visible (esencial en perfil lateral donde ojos/orejas se superponen).
    nose_th = 0.25 if coherent_face else _FACE_CONF
    if float(nose[2]) >= nose_th and _in_frame(nose, 0.01):
        ne_dists: list[tuple[float, float]] = []
        for ear in (lear, rear):
            if float(ear[2]) >= 0.40 and _in_frame(ear, 0.01):
                d = _dist_world(nose, ear, vis_w, vis_h)
                if d > 0.018 * vis_h:
                    ne_dists.append((d, float(min(nose[2], ear[2]))))
        if ne_dists:
            # La oreja más alejada de la nariz en 2D es la que está menos acortada por perspectiva.
            best_d, best_c = max(ne_dists, key=lambda item: item[0])
            # Distancia anatómica nariz -> oreja ≈ 0.44 * alto de cabeza.
            sc = best_d / (0.44 * hh_ref)
            if min_sc <= sc <= max_sc:
                # Dar menos peso si ya tenemos ojos+orejas de frente (evitar sesgo de perfil).
                w_ne = 1.1 if len(cands) >= 2 else 2.2
                cands.append((sc, w_ne * best_c))

    if not cands:
        return None, 0.0

    med = _weighted_quantile(cands, 0.50)
    filt = [(sc, w) for sc, w in cands if 0.65 * med <= sc <= 1.50 * med] or cands
    # Percentil alto (~70 %): en 3/4, ojos/orejas se acortan un poco y el mayor refleja la escala real.
    head_sc = _weighted_quantile(filt, 0.70 if len(filt) >= 2 else 0.50)
    return float(np.clip(head_sc, min_sc, max_sc)), float(sum(w for _, w in filt))


def _estimate_body_scale(
    pose_2d: np.ndarray,
    box_norm: np.ndarray,
    metrics: AvatarMetrics,
    vis_w: float,
    vis_h: float,
) -> tuple[float, float, float | None, bool]:
    """Devuelve `(escala_cuerpo, peso, escala_cabeza, es_primer_plano)`.

    Usa la cabeza como referencia invariante de proporción:
    - En primeros planos (hombros recortados en el borde inferior o ausentes), la escala la
      manda la cabeza para no encoger al avatar por hombros/caderas alucinados en el borde.
    - En planos medios/enteros, la cabeza entra como regla estructural principal y actúa como
      piso mínimo (evita que agacharse en bola encoja al avatar).
    """
    ls, rs = pose_2d[LEFT_SHOULDER], pose_2d[RIGHT_SHOULDER]
    lh, rh = pose_2d[LEFT_HIP], pose_2d[RIGHT_HIP]
    nose = pose_2d[NOSE]
    min_sc, max_sc = _scale_bounds(metrics, vis_h)

    has_sh = float(ls[2]) >= _CONF_TH and float(rs[2]) >= _CONF_TH
    has_hip = float(lh[2]) >= _CONF_TH and float(rh[2]) >= _CONF_TH
    sh_mid = 0.5 * (ls[:2] + rs[:2]) if has_sh else None
    hip_mid = 0.5 * (lh[:2] + rh[:2]) if has_hip else None
    sh_y = float(sh_mid[1]) if sh_mid is not None else 1.0
    hip_y = float(hip_mid[1]) if hip_mid is not None else 1.0

    head_sc, head_w = _estimate_head_reference_scale(
        pose_2d, metrics, vis_w, vis_h, use_avatar_head_exact=False
    )

    # Detectar primer plano de cara / busto: hombros al borde inferior (y > 0.72) o ausentes,
    # o cabeza ocupando gran parte de la pantalla con caderas fuera del cuadro.
    head_height_frac = (head_sc * metrics.ref_head_height / vis_h) if head_sc is not None else 0.0
    is_closeup = (
        head_sc is not None
        and head_w >= 1.5
        and (
            (not has_sh)
            or sh_y > 0.72
            or (head_height_frac > 0.32 and (not has_hip or hip_y > 0.88))
        )
    )

    if is_closeup and head_sc is not None:
        cu_rulers: list[tuple[float, float]] = [(head_sc, max(3.5, head_w))]
        # Si los hombros aún se ven dentro del cuadro sin tocar los bordes, cruzar con ancho de hombros.
        if has_sh and sh_y < 0.86 and _in_frame(ls, 0.04) and _in_frame(rs, 0.04):
            sh_w_sc = _dist_world(ls, rs, vis_w, vis_h) / metrics.shoulders_width
            if 0.65 * head_sc <= sh_w_sc <= 1.45 * head_sc:
                cu_rulers.append((sh_w_sc, 1.4))
        sc = float(np.clip(_weighted_quantile(cu_rulers, 0.55), min_sc, max_sc))
        return sc, float(sum(w for _, w in cu_rulers)), head_sc, True

    hip_cropped = has_hip and hip_y > 0.85
    rulers: list[tuple[float, float]] = []

    def _add(measured_world: float, rest_len: float, weight: float) -> None:
        if rest_len > 0.05 and measured_world > 0.04:
            sc = measured_world / rest_len
            if min_sc <= sc <= max_sc:
                rulers.append((sc, weight))

    # 0. Cabeza como referencia rígida principal en cada frame.
    if head_sc is not None and head_w >= 1.2:
        rulers.append((head_sc, min(3.4, 1.4 + 0.5 * head_w)))

    # 1. Torso y eje cadera -> cara.
    if has_sh and has_hip and sh_mid is not None and hip_mid is not None:
        w_torso = 1.0 if hip_cropped else 3.0
        _add(_dist_world(sh_mid, hip_mid, vis_w, vis_h), metrics.torso_height, w_torso)
        if float(nose[2]) >= _RULER_CONF and _in_frame(nose):
            w_hf = 1.0 if hip_cropped else 2.6
            _add(_dist_world(nose, hip_mid, vis_w, vis_h), metrics.hips_to_face, w_hf)

    # 2. Ancho de hombros compensado por giro lateral.
    if has_sh and _in_frame(ls) and _in_frame(rs):
        sh_w_world = _dist_world(ls, rs, vis_w, vis_h)
        cos_yaw = 1.0
        if float(nose[2]) >= _CONF_TH and sh_mid is not None:
            sh_dx = max(0.03, abs(float(ls[0] - rs[0])))
            off = abs(float(nose[0]) - float(sh_mid[0])) / (0.65 * sh_dx)
            yaw_rad = min(1.05, off * 0.85)
            cos_yaw = max(0.62, math.cos(yaw_rad))
        _add(sh_w_world / cos_yaw, metrics.shoulders_width, 2.2 * float(min(ls[2], rs[2])))

    # 3. Hombros -> rostro (peso moderado cuando ya hay torso o cabeza medida).
    if has_sh and sh_mid is not None and float(nose[2]) >= _RULER_CONF and _in_frame(nose):
        w_neck = (0.8 if (has_hip and not hip_cropped) or head_sc is not None else 1.7) * float(nose[2])
        _add(_dist_world(sh_mid, nose, vis_w, vis_h), metrics.neck_to_face, w_neck)

    # 4. Extremidades.
    for a_i, b_i, rest_l, min_c, base_w in (
        (LEFT_SHOULDER, LEFT_ELBOW, metrics.upper_arm_len, 0.42, 1.4),
        (RIGHT_SHOULDER, RIGHT_ELBOW, metrics.upper_arm_len, 0.42, 1.4),
        (LEFT_ELBOW, LEFT_WRIST, metrics.forearm_len, 0.48, 0.9),
        (RIGHT_ELBOW, RIGHT_WRIST, metrics.forearm_len, 0.48, 0.9),
        (LEFT_HIP, LEFT_KNEE, metrics.thigh_len, 0.46, 1.4),
        (RIGHT_HIP, RIGHT_KNEE, metrics.thigh_len, 0.46, 1.4),
        (LEFT_KNEE, LEFT_ANKLE, metrics.shin_len, 0.45, 1.2),
        (RIGHT_KNEE, RIGHT_ANKLE, metrics.shin_len, 0.45, 1.2),
    ):
        pa, pb = pose_2d[a_i], pose_2d[b_i]
        c_min = float(min(pa[2], pb[2]))
        if c_min >= min_c and _in_frame(pa, 0.04) and _in_frame(pb, 0.04):
            _add(_dist_world(pa, pb, vis_w, vis_h), rest_l, base_w * c_min)

    if not rulers:
        box_h = max(0.08, float(box_norm[3] - box_norm[1]))
        return float(np.clip((box_h * vis_h) / metrics.height, min_sc, max_sc)), 0.3, head_sc, False

    med = _weighted_quantile(rulers, 0.50)
    filtered = [(sc, w) for sc, w in rulers if 0.62 * med <= sc <= 1.45 * med] or rulers
    q = 0.65 if len(filtered) >= 3 else 0.58
    scale = _weighted_quantile(filtered, q)

    # Piso de proporción por cabeza: si el personaje se agacha en bola (torso acortado a cero),
    # la cabeza impide que el avatar se encoja por debajo del 82 % de su proporción real.
    if head_sc is not None and head_w >= 2.0:
        scale = max(scale, 0.82 * head_sc)

    scale = float(np.clip(scale, min_sc, max_sc))
    return scale, float(sum(w for _, w in filtered)), head_sc, False


def _estimate_frame_alignment(
    pose_2d: np.ndarray,
    box_norm: np.ndarray,
    metrics: AvatarMetrics,
    vis_w: float,
    vis_h: float,
    *,
    mode: SwapMode = "body",
    scale_margin: float = 1.12,
) -> tuple[float, float, float, float, float, bool]:
    """Devuelve `(u_anchor, v_anchor, anchor_rest_y, scale, weight, use_shoulder_roll)`."""
    ls, rs = pose_2d[LEFT_SHOULDER], pose_2d[RIGHT_SHOULDER]
    lh, rh = pose_2d[LEFT_HIP], pose_2d[RIGHT_HIP]
    has_sh = float(ls[2]) >= _CONF_TH and float(rs[2]) >= _CONF_TH
    has_hip = float(lh[2]) >= _CONF_TH and float(rh[2]) >= _CONF_TH

    min_sc, max_sc = _scale_bounds(metrics, vis_h)
    margin = max(0.70, float(scale_margin))
    face_uv = _face_anchor_uv(pose_2d)

    if mode == "head":
        head_uv = _head_skull_anchor_uv(pose_2d)
        if head_uv is not None:
            u_anchor, v_anchor, _ = head_uv
        else:
            u_anchor = 0.5 * float(box_norm[0] + box_norm[2])
            v_anchor = float(box_norm[1]) + 0.16 * float(box_norm[3] - box_norm[1])

        exact_head_sc, head_w = _estimate_head_reference_scale(
            pose_2d, metrics, vis_w, vis_h, use_avatar_head_exact=True
        )
        body_sc, body_w, _, is_closeup = _estimate_body_scale(
            pose_2d, box_norm, metrics, vis_w, vis_h
        )
        cands: list[tuple[float, float]] = []
        strong_head = exact_head_sc is not None and head_w >= 1.8
        if exact_head_sc is not None:
            cands.append((exact_head_sc, max(3.5, 1.4 * head_w)))
        if (not is_closeup) and body_w >= 1.5:
            # En modo cabeza, si tenemos medida facial fiable no dejar que unos hombros estrechos
            # (ej. niños o personajes cabezones) encojan la cabeza 3D por debajo de la real.
            if (not strong_head) or (
                exact_head_sc is not None and 0.78 * exact_head_sc <= body_sc <= 1.32 * exact_head_sc
            ):
                cands.append((body_sc, 0.7 if strong_head else 1.8))
        if has_sh and not is_closeup:
            sh_mid = 0.5 * (ls[:2] + rs[:2])
            neck_w = _dist_world(sh_mid, np.array([u_anchor, v_anchor], dtype=np.float32), vis_w, vis_h)
            if neck_w > 0.04:
                neck_sc = neck_w / metrics.neck_to_face
                if (not strong_head) or (
                    exact_head_sc is not None and 0.78 * exact_head_sc <= neck_sc <= 1.32 * exact_head_sc
                ):
                    cands.append((neck_sc, 0.6 if strong_head else 1.4))
        if not cands:
            cands.append((body_sc, 1.0))

        raw_sc = _weighted_quantile(cands, 0.65)
        scale = float(np.clip(raw_sc * margin * _HEAD_EXTRA_MARGIN, min_sc, max_sc))
        return u_anchor, v_anchor, metrics.face_center_y, scale, max(0.5, sum(w for _, w in cands)), False

    # --- Modo cuerpo completo ---
    body_scale, body_weight, _, is_closeup = _estimate_body_scale(
        pose_2d, box_norm, metrics, vis_w, vis_h
    )
    scale = float(np.clip(body_scale * margin, min_sc, max_sc))

    # En primeros planos (hombros recortados abajo o ausentes), anclar directamente al rostro para
    # que la cara del avatar coincida píxel a píxel con la del personaje en vez de bajar al pecho.
    if is_closeup and face_uv is not None:
        return face_uv[0], face_uv[1], metrics.face_center_y, scale, body_weight, False

    if has_sh:
        u_sh = 0.5 * (float(ls[0]) + float(rs[0]))
        v_sh = 0.5 * (float(ls[1]) + float(rs[1]))
        return u_sh, v_sh, metrics.shoulders_y, scale, body_weight, True

    if face_uv is not None:
        return face_uv[0], face_uv[1], metrics.face_center_y, scale, body_weight, False

    if has_hip:
        return (
            0.5 * (float(lh[0]) + float(rh[0])),
            0.5 * (float(lh[1]) + float(rh[1])),
            metrics.hips_y,
            scale,
            body_weight,
            False,
        )

    return (
        0.5 * float(box_norm[0] + box_norm[2]),
        0.5 * float(box_norm[1] + box_norm[3]),
        0.5 * (metrics.bottom_y + metrics.top_y),
        scale,
        body_weight,
        False,
    )


def _smooth_series(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    radius: int = 3,
    frame_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Suavizado gaussiano bidireccional ponderado por la fiabilidad de cada frame."""
    n = int(values.shape[0])
    if n < 3 or radius <= 0:
        return values.copy()
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(0.9, radius * 0.72)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)
    out = values.copy()
    for i in range(n):
        if not valid[i]:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        sub_v = valid[lo:hi].astype(np.float32)
        if frame_weights is not None:
            sub_v = sub_v * np.clip(frame_weights[lo:hi], 0.2, 10.0)
        sub_w = weights[(lo - (i - radius)) : (hi - (i - radius))] * sub_v
        w_sum = float(sub_w.sum())
        if w_sum > 1e-6:
            out[i] = float(np.dot(values[lo:hi], sub_w) / w_sum)
    return out


def _clamp_scale_spikes(log_scales: np.ndarray, valid: np.ndarray, *, radius: int = 9) -> np.ndarray:
    """Rechaza picos bruscos de escala (>30 % respecto a la mediana local del plano)."""
    n = int(log_scales.shape[0])
    out = log_scales.copy()
    if n < 5:
        return out
    max_dev = math.log(1.30)
    for i in range(n):
        if not valid[i]:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        win = log_scales[lo:hi][valid[lo:hi]]
        if win.size < 3:
            continue
        med = float(np.median(win))
        if abs(float(out[i]) - med) > max_dev:
            out[i] = med
    return out


def _torso_roll_rad(pose_2d: np.ndarray, vis_w: float, vis_h: float) -> float:
    """Ángulo 360° de inclinación del torso (en radianes, 0 = erguido, ±pi = cabeza abajo)."""
    ls, rs = pose_2d[LEFT_SHOULDER], pose_2d[RIGHT_SHOULDER]
    lh, rh = pose_2d[LEFT_HIP], pose_2d[RIGHT_HIP]
    if (
        float(ls[2]) < _CONF_TH
        or float(rs[2]) < _CONF_TH
        or float(lh[2]) < _CONF_TH
        or float(rh[2]) < _CONF_TH
    ):
        return 0.0
    dx = (0.5 * (float(ls[0]) + float(rs[0])) - 0.5 * (float(lh[0]) + float(rh[0]))) * vis_w
    dy_up = (0.5 * (float(lh[1]) + float(rh[1])) - 0.5 * (float(ls[1]) + float(rs[1]))) * vis_h
    if math.hypot(dx, dy_up) < 0.04:
        return 0.0
    raw = -math.atan2(dx, dy_up)
    if abs(raw) <= math.radians(20.0):
        return 0.0
    return raw


def compute_shot_model_matrices(
    track: CharacterTrack,
    metrics: AvatarMetrics,
    vis_w: float,
    vis_h: float,
    *,
    mode: SwapMode = "body",
    scale_margin: float = 1.12,
) -> list[np.ndarray]:
    """Precalcula y suaviza las matrices `model` 4×4 para todos los frames de un plano."""
    n = track.frame_count
    if n == 0:
        return []

    min_sc, max_sc = _scale_bounds(metrics, vis_h)
    # Suavizamos directamente la traslación del origen `(tx, ty)` y `log(escala)`: así cambiar
    # suavemente entre ancla de cara (primer plano) y ancla de hombros (plano medio) nunca da saltos.
    log_scales = np.zeros((n,), dtype=np.float32)
    weights = np.ones((n,), dtype=np.float32)
    raw_u = np.zeros((n,), dtype=np.float32)
    raw_v = np.zeros((n,), dtype=np.float32)
    raw_ry = np.zeros((n,), dtype=np.float32)
    use_roll = np.zeros((n,), dtype=np.bool_)
    roll_sin = np.zeros((n,), dtype=np.float32)
    roll_cos = np.ones((n,), dtype=np.float32)
    valid = track.valid.astype(np.bool_)

    for i in range(n):
        if not valid[i]:
            continue
        u, v, ry, sc, wt, sh_roll = _estimate_frame_alignment(
            track.pose_2d[i],
            track.boxes[i],
            metrics,
            vis_w,
            vis_h,
            mode=mode,
            scale_margin=scale_margin,
        )
        raw_u[i] = u
        raw_v[i] = v
        raw_ry[i] = ry
        use_roll[i] = sh_roll
        log_scales[i] = math.log(max(min_sc, sc))
        weights[i] = wt
        if sh_roll:
            r = _torso_roll_rad(track.pose_2d[i], vis_w, vis_h)
            roll_sin[i] = math.sin(r)
            roll_cos[i] = math.cos(r)

    log_scales = _clamp_scale_spikes(log_scales, valid, radius=9)
    log_scales = _smooth_series(log_scales, valid, radius=8, frame_weights=weights)
    if mode == "body":
        roll_sin = _smooth_series(roll_sin, valid, radius=2)
        roll_cos = _smooth_series(roll_cos, valid, radius=2)

    txs = np.zeros((n,), dtype=np.float32)
    tys = np.zeros((n,), dtype=np.float32)
    scales = np.ones((n,), dtype=np.float32)
    for i in range(n):
        if not valid[i]:
            continue
        sc = float(np.clip(math.exp(float(log_scales[i])), min_sc, max_sc))
        scales[i] = sc
        wx, wy = _norm_to_world_xy(float(raw_u[i]), float(raw_v[i]), vis_w, vis_h)
        if use_roll[i]:
            r_ang = math.atan2(float(roll_sin[i]), float(roll_cos[i]))
            ax = -math.sin(r_ang) * metrics.torso_height
            ay = metrics.hips_y + math.cos(r_ang) * metrics.torso_height
            txs[i] = wx - ax * sc
            tys[i] = wy - ay * sc
        else:
            txs[i] = wx
            tys[i] = wy - float(raw_ry[i]) * sc

    txs = _smooth_series(txs, valid, radius=2)
    tys = _smooth_series(tys, valid, radius=2)

    matrices: list[np.ndarray] = []
    for i in range(n):
        if not valid[i]:
            matrices.append(np.eye(4, dtype=np.float32))
            continue
        sc = float(scales[i])
        matrices.append(
            mat4_trs(
                translation=np.array([float(txs[i]), float(tys[i]), 0.0], dtype=np.float32),
                scale=np.array([sc, sc, sc], dtype=np.float32),
            )
        )
    return matrices


def compute_avatar_model_matrix(
    pose_2d: np.ndarray,
    box_norm: np.ndarray,
    metrics: AvatarMetrics,
    vis_w: float,
    vis_h: float,
    *,
    mode: SwapMode = "body",
    scale_margin: float = 1.12,
) -> np.ndarray:
    """Calcula la matriz `model` 4×4 para un único frame (sin suavizado temporal)."""
    u, v, rest_y, sc, _, _ = _estimate_frame_alignment(
        pose_2d,
        box_norm,
        metrics,
        vis_w,
        vis_h,
        mode=mode,
        scale_margin=scale_margin,
    )
    wx, wy = _norm_to_world_xy(u, v, vis_w, vis_h)
    ty = wy - rest_y * sc
    return mat4_trs(
        translation=np.array([wx, ty, 0.0], dtype=np.float32),
        scale=np.array([sc, sc, sc], dtype=np.float32),
    )
