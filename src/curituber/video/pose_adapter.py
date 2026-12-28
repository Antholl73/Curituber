"""Puente de trayectoria 2D (`CharacterTrack`) a `TrackingFrame` con levantamiento 3D anatómico."""

from __future__ import annotations

import math

import numpy as np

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
    POSE_LANDMARK_COUNT,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.core.types import PostureMode, PostureState, TrackingFrame
from curituber.video.contracts import CharacterTrack

_CONF_TH = 0.22
_VIS_ACTIVE = 0.35
# Longitudes anatómicas en metros (proporcionales a un torso hombros->cadera de 0.52 m).
_L_THIGH = 0.48
_L_SHIN = 0.42
_L_UPPER_ARM = 0.28
_L_FOREARM = 0.25

_ZERO_HAND_WORLD = np.zeros((21, 3), dtype=np.float32)
_ZERO_HAND_IMAGE = np.zeros((21, 2), dtype=np.float32)
_ZERO_FACE = np.zeros((478, 2), dtype=np.float32)


def _calibrate_rtmpose_vis(raw_conf: np.ndarray, valid: bool) -> np.ndarray:
    """Escala picos SimCC de RTMPose (`~0.20..0.65`) al rango de visibilidad de MediaPipe."""
    if not valid:
        return np.zeros((POSE_LANDMARK_COUNT,), dtype=np.float32)
    vis = np.where(
        raw_conf >= _CONF_TH,
        np.clip((raw_conf - 0.10) / 0.45, _VIS_ACTIVE, 0.98),
        0.0,
    )
    return vis.astype(np.float32)


def _estimate_torso_roll_deg(pose_2d: np.ndarray, aspect: float) -> float:
    """Inclinación lateral 360° del torso (`0°` vertical, `±90°` tumbado, `±180°` cabeza abajo).

    Signo OpenGL alrededor de +Z: positivo inclina +Y hacia -X (izquierda de pantalla),
    negativo inclina +Y hacia +X (derecha de pantalla).
    """
    ls, rs = pose_2d[LEFT_SHOULDER], pose_2d[RIGHT_SHOULDER]
    lh, rh = pose_2d[LEFT_HIP], pose_2d[RIGHT_HIP]
    if (
        float(ls[2]) < _CONF_TH
        or float(rs[2]) < _CONF_TH
        or float(lh[2]) < _CONF_TH
        or float(rh[2]) < _CONF_TH
    ):
        return 0.0
    sh_x = 0.5 * (float(ls[0]) + float(rs[0]))
    sh_y = 0.5 * (float(ls[1]) + float(rs[1]))
    hip_x = 0.5 * (float(lh[0]) + float(rh[0]))
    hip_y = 0.5 * (float(lh[1]) + float(rh[1]))
    dx = (sh_x - hip_x) * aspect
    dy_up = hip_y - sh_y  # >0 cuando los hombros están arriba de la cadera
    if math.hypot(dx, dy_up) < 0.03:
        return 0.0
    return -math.degrees(math.atan2(dx, dy_up))


def _has_coherent_face_eyes(pose_2d: np.ndarray, aspect: float, min_conf: float = 0.25) -> bool:
    """True si nariz y ambos ojos forman un triángulo facial válido (cubre anime/alienígenas)."""
    nose, le, re = pose_2d[NOSE], pose_2d[LEFT_EYE], pose_2d[RIGHT_EYE]
    if float(nose[2]) < min_conf or float(le[2]) < min_conf or float(re[2]) < min_conf:
        return False
    eye_dx = (float(le[0]) - float(re[0])) * aspect
    eye_dy = float(le[1]) - float(re[1])
    eye_dist = math.hypot(eye_dx, eye_dy)
    if eye_dist < 0.025:
        return False
    if abs(eye_dy) > 0.75 * eye_dist:
        return False
    eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
    eye_mid_y = 0.5 * (float(le[1]) + float(re[1]))
    nose_drop = float(nose[1]) - eye_mid_y
    nose_off = abs((float(nose[0]) - eye_mid_x) * aspect)
    return (-0.30 * eye_dist <= nose_drop <= 1.85 * eye_dist) and (nose_off <= 1.25 * eye_dist)


def _estimate_yaw_deg(
    pose_2d: np.ndarray,
    aspect: float,
    *,
    ref_sh_to_torso: float = 0.68,
    ref_hip_to_torso: float = 0.45,
    ref_ear_to_torso: float = 0.26,
    prev_yaw_deg: float = 0.0,
) -> float:
    """Estima el giro horizontal continuo de 360° (`[-180°, +180°]`, `+` hacia izq. de pantalla).

    Combina hombros, caderas y orejas para distinguir frente/perfil/espalda con precisión (sin
    dejarse engañar por la nariz predicha en la nuca por RTMPose), usa el desplazamiento de nariz
    en vista frontal y mantiene continuidad de signo en giros completos de 360°.
    """
    ls, rs = pose_2d[LEFT_SHOULDER], pose_2d[RIGHT_SHOULDER]
    if float(ls[2]) < _CONF_TH or float(rs[2]) < _CONF_TH:
        return 0.0

    sh_dx = (float(ls[0]) - float(rs[0])) * aspect
    sh_mid_x = 0.5 * (float(ls[0]) + float(rs[0]))
    sh_mid_y = 0.5 * (float(ls[1]) + float(rs[1]))
    sh_span = max(0.04, abs(sh_dx))

    nose = pose_2d[NOSE]
    le_ear, re_ear = pose_2d[LEFT_EAR], pose_2d[RIGHT_EAR]
    le_eye, re_eye = pose_2d[LEFT_EYE], pose_2d[RIGHT_EYE]
    has_nose = float(nose[2]) >= _CONF_TH
    has_both_ears = float(le_ear[2]) >= _CONF_TH and float(re_ear[2]) >= _CONF_TH
    has_both_eyes = float(le_eye[2]) >= _CONF_TH and float(re_eye[2]) >= _CONF_TH

    # Referencia de torso (invariante al giro en Y) + caderas para consenso frente/espalda.
    lh, rh = pose_2d[LEFT_HIP], pose_2d[RIGHT_HIP]
    has_hips = float(lh[2]) >= _CONF_TH and float(rh[2]) >= _CONF_TH
    if has_hips:
        hip_dx = (float(lh[0]) - float(rh[0])) * aspect
        hip_mid_x = 0.5 * (float(lh[0]) + float(rh[0]))
        hip_mid_y = 0.5 * (float(lh[1]) + float(rh[1]))
        torso_len = math.hypot((sh_mid_x - hip_mid_x) * aspect, hip_mid_y - sh_mid_y)
    else:
        hip_dx = 0.0
        torso_len = 0.0

    ear_dx = (float(le_ear[0]) - float(re_ear[0])) * aspect if has_both_ears else 0.0
    eye_dx = (float(le_eye[0]) - float(re_eye[0])) * aspect if has_both_eyes else 0.0
    ear_conf_diff = float(le_ear[2]) - float(re_ear[2])

    # Consenso multi-articulación de cos(yaw): +1 frente, 0 perfil, -1 espalda completa.
    signed_cos: float | None = None
    if torso_len > 0.08:
        ref_sh_w = max(0.06, ref_sh_to_torso * torso_len)
        cos_sum = 0.58 * float(np.clip(sh_dx / ref_sh_w, -1.0, 1.0))
        w_sum = 0.58
        if has_hips:
            ref_hip_w = max(0.04, ref_hip_to_torso * torso_len)
            cos_sum += 0.27 * float(np.clip(hip_dx / ref_hip_w, -1.0, 1.0))
            w_sum += 0.27
        if has_both_ears:
            ref_ear_w = max(0.025, ref_ear_to_torso * torso_len)
            cos_sum += 0.15 * float(np.clip(ear_dx / ref_ear_w, -1.0, 1.0))
            w_sum += 0.15
        signed_cos = float(np.clip(cos_sum / w_sum, -1.0, 1.0))

        # Proteger solo contra ruido de hombros cuando caderas, orejas y ojos miran claramente al frente.
        clearly_front_rest = (
            (not has_hips or hip_dx > 0.025)
            and (not has_both_ears or ear_dx > 0.015)
            and (not has_both_eyes or eye_dx > 0.010)
        )
        if signed_cos < 0.0 and clearly_front_rest and has_hips and (has_both_ears or has_both_eyes):
            signed_cos = max(signed_cos, 0.0)

    # Signo de dirección del giro (+ hacia izq. de pantalla, - hacia der.).
    # Nota anatómica: girando hacia izq. (+), la oreja izquierda apunta a cámara (`ear_conf_diff > 0`).
    sign = 0.0
    in_deep_back = signed_cos is not None and signed_cos < -0.45
    near_full_back = signed_cos is not None and signed_cos < -0.90
    if in_deep_back and not near_full_back and abs(prev_yaw_deg) > 45.0:
        sign = 1.0 if prev_yaw_deg >= 0.0 else -1.0
    if sign == 0.0 and has_nose:
        nose_rel = (float(nose[0]) - sh_mid_x) * aspect
        thresh = 0.022 if near_full_back else 0.014
        if abs(nose_rel) > thresh:
            sign = -1.0 if nose_rel > 0.0 else 1.0
    if sign == 0.0:
        if abs(ear_conf_diff) > 0.06:
            sign = 1.0 if ear_conf_diff > 0.0 else -1.0
        elif float(le_ear[2]) >= _CONF_TH and float(re_ear[2]) < _CONF_TH:
            sign = 1.0
        elif float(re_ear[2]) >= _CONF_TH and float(le_ear[2]) < _CONF_TH:
            sign = -1.0
        elif abs(prev_yaw_deg) > 10.0:
            sign = 1.0 if prev_yaw_deg >= 0.0 else -1.0
        else:
            sign = 1.0

    # Giro frontal preciso por nariz (evita ruido de `acos` cerca de 0°).
    frontal_yaw = 0.0
    if has_nose:
        nose_offset = ((float(nose[0]) - sh_mid_x) * aspect) / max(0.06, sh_span * 0.65)
        frontal_yaw = float(np.clip(-nose_offset * 55.0, -78.0, 78.0))
    elif float(le_ear[2]) >= _CONF_TH and float(re_ear[2]) < _CONF_TH:
        frontal_yaw = 55.0
    elif float(re_ear[2]) >= _CONF_TH and float(le_ear[2]) < _CONF_TH:
        frontal_yaw = -55.0

    if signed_cos is not None:
        mag_deg = math.degrees(math.acos(signed_cos))
        cont_yaw = sign * mag_deg
        # Cerca de frente (`signed_cos > 0.65`) priorizar la nariz; en perfil/espalda el coseno continuo.
        front_w = float(np.clip((signed_cos - 0.55) / 0.30, 0.0, 1.0)) if has_nose else 0.0
        return front_w * frontal_yaw + (1.0 - front_w) * cont_yaw

    # Respaldo sin torso completo (p. ej. plano medio superior): usar hombros + orejas/ojos.
    back_votes = int(sh_dx < -0.025) + int(has_both_ears and ear_dx < -0.015) + int(has_both_eyes and eye_dx < -0.010)
    if back_votes >= 2 or (sh_dx < -0.035 and (not has_nose or float(nose[2]) < 0.45)):
        return sign * 172.0
    return frontal_yaw


def compute_shot_yaw_series(
    track: CharacterTrack,
    image_aspect: float,
    *,
    radius: int = 3,
) -> np.ndarray:
    """Calcula y suaviza circularmente (`sin/cos`) el giro 360° del cuerpo en todo un plano."""
    n = track.frame_count
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    # Estimar proporciones frontales propias del personaje (hombros, caderas y orejas / torso).
    sh_ratios: list[float] = []
    hip_ratios: list[float] = []
    ear_ratios: list[float] = []
    for i in range(n):
        if not track.valid[i]:
            continue
        p = track.pose_2d[i]
        ls, rs, lh, rh = p[LEFT_SHOULDER], p[RIGHT_SHOULDER], p[LEFT_HIP], p[RIGHT_HIP]
        if min(ls[2], rs[2], lh[2], rh[2]) < 0.35:
            continue
        sh_dx = (float(ls[0]) - float(rs[0])) * image_aspect
        hip_dx = (float(lh[0]) - float(rh[0])) * image_aspect
        sh_m = 0.5 * (ls[:2] + rs[:2])
        hip_m = 0.5 * (lh[:2] + rh[:2])
        t_len = math.hypot((float(sh_m[0]) - float(hip_m[0])) * image_aspect, float(hip_m[1]) - float(sh_m[1]))
        if t_len <= 0.08:
            continue
        # Usar vistas frontales o de espaldas planas (evitar perfiles) para medir el ancho real.
        if abs(sh_dx) > 0.03:
            r_sh = abs(sh_dx) / t_len
            if 0.35 <= r_sh <= 1.10:
                sh_ratios.append(r_sh)
        if abs(hip_dx) > 0.02:
            r_hip = abs(hip_dx) / t_len
            if 0.22 <= r_hip <= 0.80:
                hip_ratios.append(r_hip)
        le_ear, re_ear = p[LEFT_EAR], p[RIGHT_EAR]
        if min(le_ear[2], re_ear[2]) >= 0.35:
            ear_w = abs(float(le_ear[0]) - float(re_ear[0])) * image_aspect
            r_ear = ear_w / t_len
            if 0.12 <= r_ear <= 0.55:
                ear_ratios.append(r_ear)

    ref_sh = float(np.clip(np.percentile(sh_ratios, 75), 0.48, 0.85)) if len(sh_ratios) >= 5 else 0.68
    ref_hip = float(np.clip(np.percentile(hip_ratios, 75), 0.30, 0.62)) if len(hip_ratios) >= 5 else 0.45
    ref_ear = float(np.clip(np.percentile(ear_ratios, 75), 0.16, 0.42)) if len(ear_ratios) >= 5 else 0.26

    raw = np.zeros((n,), dtype=np.float32)
    prev = 0.0
    for i in range(n):
        if not track.valid[i]:
            continue
        p = track.pose_2d[i]
        roll = _estimate_torso_roll_deg(p, image_aspect)
        if abs(roll) > 35.0:
            raw[i] = 0.0
            prev = 0.0
            continue
        y = _estimate_yaw_deg(
            p,
            image_aspect,
            ref_sh_to_torso=ref_sh,
            ref_hip_to_torso=ref_hip,
            ref_ear_to_torso=ref_ear,
            prev_yaw_deg=prev,
        )
        raw[i] = y
        prev = y

    if n < 3 or radius <= 0:
        return raw

    # Suavizado circular sobre `(sin, cos)` para cruzar ±180° sin saltos.
    rads = np.deg2rad(raw)
    sin_y = np.sin(rads).astype(np.float32)
    cos_y = np.cos(rads).astype(np.float32)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(0.9, radius * 0.72)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)
    out = raw.copy()
    valid = track.valid.astype(np.bool_)
    for i in range(n):
        if not valid[i]:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        sub_w = weights[(lo - (i - radius)) : (hi - (i - radius))] * valid[lo:hi].astype(np.float32)
        w_sum = float(sub_w.sum())
        if w_sum > 1e-6:
            s_m = float(np.dot(sin_y[lo:hi], sub_w) / w_sum)
            c_m = float(np.dot(cos_y[lo:hi], sub_w) / w_sum)
            out[i] = float(math.degrees(math.atan2(s_m, c_m)))
    return out


def _estimate_head_euler(
    pose_2d: np.ndarray, aspect: float, body_yaw_deg: float
) -> tuple[np.ndarray, float]:
    """Estima `[pitch, yaw, roll]` mundial OpenGL en grados; se apaga suavemente al voltear.

    Convención OpenGL (`quat_from_euler_xyz_deg`): `+yaw` gira hacia `+X` (derecha de pantalla),
    inverso a `body_yaw_deg` (`+` hacia izquierda). En perfil o espalda (>78° o con ojos/orejas
    invertidos) devuelve confianza 0 para que la cabeza siga al cuerpo sin resistirse.
    """
    euler = np.zeros((3,), dtype=np.float32)
    abs_body_yaw = abs(float(body_yaw_deg))
    if abs_body_yaw >= 78.0:
        return euler, 0.0

    nose = pose_2d[NOSE]
    le, re = pose_2d[LEFT_EYE], pose_2d[RIGHT_EYE]
    if float(nose[2]) < _CONF_TH or float(le[2]) < _CONF_TH or float(re[2]) < _CONF_TH:
        return euler, 0.0

    eye_dx = (float(le[0]) - float(re[0])) * aspect
    eye_dy = float(le[1]) - float(re[1])
    # Si los ojos están invertidos izq<->der (espalda) o colapsados en perfil puro, no hay rostro frontal.
    if eye_dx <= 0.002:
        return euler, 0.0
    le_ear, re_ear = pose_2d[LEFT_EAR], pose_2d[RIGHT_EAR]
    if float(le_ear[2]) >= _CONF_TH and float(re_ear[2]) >= _CONF_TH:
        if (float(le_ear[0]) - float(re_ear[0])) * aspect < -0.010:
            return euler, 0.0

    eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
    eye_mid_y = 0.5 * (float(le[1]) + float(re[1]))
    eye_dist = math.hypot(eye_dx, eye_dy)
    if eye_dist < 1e-4:
        return euler, 0.0

    roll_deg = float(np.clip(-math.degrees(math.atan2(eye_dy, max(1e-4, abs(eye_dx)))), -35.0, 35.0))
    # `+yaw_rel_gl` cuando la nariz se desplaza hacia la derecha de pantalla (+X).
    yaw_rel_gl = ((float(nose[0]) - eye_mid_x) * aspect) / max(0.02, eye_dist * 0.75)
    rel_turn = float(np.clip(yaw_rel_gl * 28.0, -28.0, 28.0))
    yaw_deg = float(np.clip(-float(body_yaw_deg) + rel_turn, -75.0, 75.0))
    nose_drop = (float(nose[1]) - eye_mid_y) / max(0.02, eye_dist)
    pitch_deg = float(np.clip((nose_drop - 0.52) * 35.0, -30.0, 30.0))

    euler[0] = pitch_deg
    euler[1] = yaw_deg
    euler[2] = roll_deg
    # Desvanecimiento suave entre 45° y 78° para entregar el control al cuello sin tirones.
    front_fade = float(np.clip((78.0 - abs_body_yaw) / 33.0, 0.0, 1.0))
    conf = float(min(nose[2], le[2], re[2])) * front_fade
    return euler, float(np.clip(conf, 0.0, 1.0))


def _pseudo_blink(timestamp_s: float) -> float:
    """Parpadeo determinista con ritmo humano (~cada 3.8 s)."""
    cycle = timestamp_s % 3.8
    if cycle < 0.08:
        return float(cycle / 0.08)
    if cycle < 0.22:
        return float(1.0 - (cycle - 0.08) / 0.14)
    return 0.0


def _lift_limbs_3d(
    world: np.ndarray,
    pose_img: np.ndarray,
    vis: np.ndarray,
    yaw_deg: float,
    *,
    upright: bool = True,
    pose_depth: np.ndarray | None = None,
) -> None:
    """Estima profundidad Z (`-Z` hacia cámara en MediaPipe) combinando escorzo 2D y profundidad monocular.

    Resuelve dos casos clave en videos 2D:
    1. Sentado / agachado: cuando el muslo se acorta en 2D, la rodilla sale hacia delante y la
       pantorrilla cae verticalmente (incluso si el encuadre recorta los tobillos).
    2. Brazos con profundidad real: usa `pose_depth` (cuando está disponible) para distinguir
       brazos proyectados hacia cámara (`-Z`) de brazos recogidos detrás del torso (`+Z`), y separa
       en profundidad dos manos cercanas frente al pecho.
    """
    # Dirección frontal del personaje en MediaPipe world (-Z = frente hacia cámara si yaw=0).
    front_z = -math.cos(math.radians(yaw_deg))
    if abs(front_z) < 0.20:
        front_z = -0.20 if front_z <= 0.0 else 0.20
    front_sign = math.copysign(1.0, front_z)

    # --- Piernas (sentado / de pie; omitir síntesis de gravedad en acrobacias inclinadas) ---
    for hip_i, knee_i, ankle_i in (
        (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    ):
        if vis[hip_i] < _VIS_ACTIVE or vis[knee_i] < _VIS_ACTIVE:
            continue
        dx_t = float(world[knee_i, 0] - world[hip_i, 0])
        dy_t = float(world[knee_i, 1] - world[hip_i, 1])  # +Y = abajo en MediaPipe
        len_2d_t = math.hypot(dx_t, dy_t)
        if upright:
            dz_len = math.sqrt(max(0.0, _L_THIGH * _L_THIGH - len_2d_t * len_2d_t))
            dz_vert = math.sqrt(max(0.0, 0.42 * 0.42 - max(0.0, dy_t) ** 2))
            dz_t = max(dz_len, 0.72 * dz_vert)
            if dy_t > 0.36 and abs(dx_t) < 0.16:
                dz_t *= 0.30
            world[knee_i, 2] = world[hip_i, 2] + dz_t * front_sign
        else:
            # En breakdance/pino conservar el plano 2D del cuerpo con profundidad moderada.
            dz_len = math.sqrt(max(0.0, _L_THIGH * _L_THIGH - len_2d_t * len_2d_t))
            world[knee_i, 2] = world[hip_i, 2] + 0.35 * dz_len * front_sign
        thigh_forward = abs(float(world[knee_i, 2] - world[hip_i, 2]))

        ankle_ok = vis[ankle_i] >= _VIS_ACTIVE
        dy_s = float(world[ankle_i, 1] - world[knee_i, 1]) if ankle_ok else 0.0
        clipped_bottom = upright and ankle_ok and float(pose_img[knee_i, 1]) > 0.72 and dy_s < 0.24
        if upright and (thigh_forward > 0.12 or dy_t < 0.34) and (not ankle_ok or clipped_bottom):
            world[ankle_i, 0] = world[knee_i, 0]
            world[ankle_i, 1] = world[knee_i, 1] + 0.42
            world[ankle_i, 2] = world[knee_i, 2] - 0.08 * front_sign
            vis[ankle_i] = max(float(vis[ankle_i]), 0.60)
        elif ankle_ok:
            dx_s = float(world[ankle_i, 0] - world[knee_i, 0])
            len_2d_s = math.hypot(dx_s, dy_s)
            dz_s = math.sqrt(max(0.0, _L_SHIN * _L_SHIN - len_2d_s * len_2d_s))
            world[ankle_i, 2] = world[knee_i, 2] - (0.70 if upright else 0.35) * dz_s * front_sign

    # --- Brazos (hombro -> codo -> muñeca) ---
    has_depth = pose_depth is not None and pose_depth.shape[0] == POSE_LANDMARK_COUNT
    for sh_i, el_i, wr_i in (
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    ):
        if vis[sh_i] < _VIS_ACTIVE or vis[el_i] < _VIS_ACTIVE:
            continue
        dx_u = float(world[el_i, 0] - world[sh_i, 0])
        dy_u = float(world[el_i, 1] - world[sh_i, 1])
        len_2d_u = math.hypot(dx_u, dy_u)
        if has_depth:
            dz_u = math.sqrt(max(0.0, 0.30 * 0.30 - len_2d_u * len_2d_u))
            d_sh = float(pose_depth[sh_i])  # type: ignore[index]
            d_el = float(pose_depth[el_i])  # type: ignore[index]
            # Positivo = codo más cerca de cámara que hombro/torso -> -Z en MediaPipe.
            cue_u = 0.65 * (d_el - d_sh) + 0.35 * d_el
            default_u = 0.45 * front_sign
            depth_drive_u = -math.tanh(cue_u / 0.16)
            trust_u = min(1.0, abs(cue_u) / 0.12)
            gain_u = (1.0 - trust_u) * default_u + trust_u * (0.90 * depth_drive_u)
            du_z = gain_u * dz_u
            if abs(cue_u) > 0.10 and abs(du_z) < 0.06:
                du_z += -0.10 * math.tanh(cue_u / 0.22)
            world[el_i, 2] = world[sh_i, 2] + du_z
        else:
            dz_u = math.sqrt(max(0.0, _L_UPPER_ARM * _L_UPPER_ARM - len_2d_u * len_2d_u))
            world[el_i, 2] = world[sh_i, 2] + 0.55 * dz_u * front_sign

        if vis[wr_i] < _VIS_ACTIVE:
            continue
        dx_l = float(world[wr_i, 0] - world[el_i, 0])
        dy_l = float(world[wr_i, 1] - world[el_i, 1])
        len_2d_l = math.hypot(dx_l, dy_l)
        if has_depth:
            dz_l = 0.25 if len_2d_l < 0.05 else math.sqrt(max(0.0, 0.27 * 0.27 - len_2d_l * len_2d_l))
            d_el = float(pose_depth[el_i])  # type: ignore[index]
            d_wr = float(pose_depth[wr_i])  # type: ignore[index]
            cue_l = 0.70 * (d_wr - d_el) + 0.30 * d_wr
            default_l = 0.70 * front_sign
            depth_drive_l = -math.tanh(cue_l / 0.14)
            trust_l = min(1.0, abs(cue_l) / 0.10)
            gain_l = (1.0 - trust_l) * default_l + trust_l * (0.96 * depth_drive_l)
            dl_z = gain_l * dz_l
            if abs(cue_l) > 0.10 and abs(dl_z) < 0.08:
                dl_z += -0.14 * math.tanh(cue_l / 0.20)
            world[wr_i, 2] = world[el_i, 2] + dl_z
        elif len_2d_l < 0.05:
            # Muñeca prácticamente encima del codo en 2D: proyectar hacia el frente suavemente.
            world[wr_i, 2] = world[el_i, 2] + 0.22 * front_sign
        else:
            dz_l = math.sqrt(max(0.0, _L_FOREARM * _L_FOREARM - len_2d_l * len_2d_l))
            world[wr_i, 2] = world[el_i, 2] + 0.75 * dz_l * front_sign

    # --- Manos cercanas frente al pecho: holgura frontal y separación limpia en Z ---
    if (
        upright
        and vis[LEFT_SHOULDER] >= _VIS_ACTIVE
        and vis[RIGHT_SHOULDER] >= _VIS_ACTIVE
        and vis[LEFT_WRIST] >= _VIS_ACTIVE
        and vis[RIGHT_WRIST] >= _VIS_ACTIVE
    ):
        sh_mid_x = 0.5 * float(world[LEFT_SHOULDER, 0] + world[RIGHT_SHOULDER, 0])
        sh_mid_y = 0.5 * float(world[LEFT_SHOULDER, 1] + world[RIGHT_SHOULDER, 1])
        sh_mid_z = 0.5 * float(world[LEFT_SHOULDER, 2] + world[RIGHT_SHOULDER, 2])
        wr_dist = math.hypot(
            float(world[LEFT_WRIST, 0] - world[RIGHT_WRIST, 0]),
            float(world[LEFT_WRIST, 1] - world[RIGHT_WRIST, 1]),
        )
        near_chest = (
            abs(0.5 * float(world[LEFT_WRIST, 0] + world[RIGHT_WRIST, 0]) - sh_mid_x) < 0.24
            and (sh_mid_y - 0.12) <= 0.5 * float(world[LEFT_WRIST, 1] + world[RIGHT_WRIST, 1]) <= (sh_mid_y + 0.62)
        )
        if wr_dist < 0.20 and near_chest:
            both_front = front_sign < 0.0 and (
                not has_depth
                or min(float(pose_depth[LEFT_WRIST]), float(pose_depth[RIGHT_WRIST])) >= -0.06  # type: ignore[index]
            )
            if both_front:
                # Adelantar suavemente frente a la esfera anticolisión del pecho (`r = 0.145 m`).
                world[LEFT_WRIST, 2] = min(float(world[LEFT_WRIST, 2]), sh_mid_z - 0.18)
                world[RIGHT_WRIST, 2] = min(float(world[RIGHT_WRIST, 2]), sh_mid_z - 0.18)
            if has_depth:
                diff_lr = float(pose_depth[LEFT_WRIST] - pose_depth[RIGHT_WRIST])  # type: ignore[index]
                if abs(diff_lr) >= 0.025:
                    front_i, back_i = (
                        (LEFT_WRIST, RIGHT_WRIST) if diff_lr > 0.0 else (RIGHT_WRIST, LEFT_WRIST)
                    )
                    if float(world[front_i, 2]) > float(world[back_i, 2]) - 0.045:
                        mid_z = 0.5 * float(world[front_i, 2] + world[back_i, 2])
                        world[front_i, 2] = mid_z - 0.025
                        world[back_i, 2] = mid_z + 0.025


def track_frame_to_tracking_frame(
    track: CharacterTrack,
    local_idx: int,
    *,
    fps: float,
    image_aspect: float,
    allow_mouth: bool = False,
    override_yaw_deg: float | None = None,
) -> TrackingFrame:
    """Construye un `TrackingFrame` 3D desde el frame `local_idx` de `CharacterTrack`."""
    pose_2d = track.pose_2d[local_idx]
    box = track.boxes[local_idx]
    valid = bool(track.valid[local_idx])
    ts = (track.start_frame + local_idx) / max(1.0, fps)

    pose_img = pose_2d[:, :2].astype(np.float32)
    vis = _calibrate_rtmpose_vis(pose_2d[:, 2], valid)

    ls, rs = pose_2d[LEFT_SHOULDER], pose_2d[RIGHT_SHOULDER]
    lh, rh = pose_2d[LEFT_HIP], pose_2d[RIGHT_HIP]
    nose, le, re = pose_2d[NOSE], pose_2d[LEFT_EYE], pose_2d[RIGHT_EYE]
    # Coherencia geométrica permite detectar rostros de anime/alienígenas (conf >= 0.25) sin ruido.
    has_face_eyes = bool(valid and _has_coherent_face_eyes(pose_2d, image_aspect, min_conf=0.25))
    eye_span = (
        math.hypot((float(le[0]) - float(re[0])) * image_aspect, float(le[1]) - float(re[1]))
        if has_face_eyes
        else 0.0
    )

    raw_has_sh = bool(valid and float(ls[2]) >= _CONF_TH and float(rs[2]) >= _CONF_TH)
    raw_has_hip = bool(valid and float(lh[2]) >= _CONF_TH and float(rh[2]) >= _CONF_TH)
    sh_y_raw = 0.5 * (float(ls[1]) + float(rs[1])) if raw_has_sh else 1.0
    hip_y_raw = 0.5 * (float(lh[1]) + float(rh[1])) if raw_has_hip else 1.0

    # En primeros planos de cara (hombros apretados al borde inferior y cara grande), los hombros
    # y caderas en el borde están recortados/alucinados y no deben inclinar la columna lateralmente.
    sh_at_bottom = raw_has_sh and has_face_eyes and sh_y_raw > 0.72 and eye_span > 0.045
    hip_at_bottom = raw_has_hip and (
        hip_y_raw > 0.89 or (has_face_eyes and abs(hip_y_raw - sh_y_raw) < 0.14 and eye_span > 0.045)
    )

    has_shoulders = raw_has_sh and not sh_at_bottom
    has_hips = raw_has_hip and not (hip_at_bottom or sh_at_bottom)
    has_face_only = bool(has_face_eyes and not has_shoulders)

    if has_hips:
        cx = 0.5 * (float(lh[0]) + float(rh[0]))
        cy = 0.5 * (float(lh[1]) + float(rh[1]))
    elif has_shoulders:
        cx = 0.5 * (float(ls[0]) + float(rs[0]))
        sh_span = max(0.08, math.hypot((ls[0] - rs[0]) * image_aspect, ls[1] - rs[1]))
        cy = 0.5 * (float(ls[1]) + float(rs[1])) + sh_span * 1.45
    elif has_face_only:
        cx = float(nose[0])
        eye_span = max(0.03, math.hypot((le[0] - re[0]) * image_aspect, le[1] - re[1]))
        cy = float(nose[1]) + eye_span * 9.5
    else:
        cx = 0.5 * (float(box[0]) + float(box[2]))
        cy = 0.5 * (float(box[1]) + float(box[3]))

    if has_shoulders and has_hips:
        sh_mid_y = 0.5 * (float(ls[1]) + float(rs[1]))
        torso_norm = max(0.08, abs(cy - sh_mid_y))
        scale_m = 0.52 / torso_norm
    elif has_shoulders:
        sh_span = max(0.06, abs(float(ls[0]) - float(rs[0])) * image_aspect)
        scale_m = 0.36 / sh_span
    elif has_face_only:
        eye_span = max(0.03, math.hypot((le[0] - re[0]) * image_aspect, le[1] - re[1]))
        scale_m = 0.068 / eye_span
    else:
        box_h = max(0.15, float(box[3]) - float(box[1]))
        scale_m = 1.60 / box_h

    world = np.zeros((POSE_LANDMARK_COUNT, 3), dtype=np.float32)
    for i in range(POSE_LANDMARK_COUNT):
        if vis[i] >= _VIS_ACTIVE:
            world[i, 0] = (float(pose_img[i, 0]) - cx) * image_aspect * scale_m
            world[i, 1] = (float(pose_img[i, 1]) - cy) * scale_m
            world[i, 2] = 0.0

    # Primerísimo plano donde solo entra la cara: sintetizar hombros/caderas para que el solver
    # mantenga activo el giro, inclinación y parpadeo de la cabeza.
    if has_face_only:
        nose_w = world[NOSE]
        world[LEFT_SHOULDER] = nose_w + np.array([0.18, 0.18, 0.0], dtype=np.float32)
        world[RIGHT_SHOULDER] = nose_w + np.array([-0.18, 0.18, 0.0], dtype=np.float32)
        world[LEFT_HIP] = nose_w + np.array([0.12, 0.70, 0.0], dtype=np.float32)
        world[RIGHT_HIP] = nose_w + np.array([-0.12, 0.70, 0.0], dtype=np.float32)
        for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
            vis[idx] = 0.50
        has_shoulders = True

    if has_shoulders and not has_hips:
        sh_mid = 0.5 * (world[LEFT_SHOULDER] + world[RIGHT_SHOULDER])
        world[LEFT_HIP] = sh_mid + np.array([0.12, 0.52, 0.0], dtype=np.float32)
        world[RIGHT_HIP] = sh_mid + np.array([-0.12, 0.52, 0.0], dtype=np.float32)
        vis[LEFT_HIP] = max(float(vis[LEFT_HIP]), 0.50)
        vis[RIGHT_HIP] = max(float(vis[RIGHT_HIP]), 0.50)

    torso_roll_deg = _estimate_torso_roll_deg(pose_2d, image_aspect) if (has_shoulders and has_hips) else 0.0
    acrobatic = abs(torso_roll_deg) > 35.0

    knees_vis = 0
    for hip_i, knee_i, ankle_i in (
        (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    ):
        # En pose erguida, descartar rodillas apretadas al borde inferior (plano de cintura arriba).
        knee_cropped = (not acrobatic) and (
            float(pose_img[knee_i, 1]) > 0.89
            or (float(pose_img[hip_i, 1]) > 0.77 and float(pose_2d[knee_i, 2]) < 0.52)
        )
        if knee_cropped:
            vis[knee_i] = 0.0
            vis[ankle_i] = 0.0
        elif float(vis[knee_i]) >= _VIS_ACTIVE:
            knees_vis += 1

    if acrobatic:
        yaw_deg = 0.0
    elif override_yaw_deg is not None and has_shoulders:
        yaw_deg = float(override_yaw_deg)
    elif has_shoulders:
        yaw_deg = _estimate_yaw_deg(pose_2d, image_aspect)
    else:
        yaw_deg = 0.0
    if has_shoulders:
        frame_depth = (
            track.pose_depth[local_idx]
            if (track.pose_depth is not None and local_idx < track.pose_depth.shape[0])
            else None
        )
        _lift_limbs_3d(
            world,
            pose_img,
            vis,
            yaw_deg,
            upright=not acrobatic,
            pose_depth=frame_depth,
        )

    hip_roll_deg = 0.0
    if has_hips:
        hdx = (float(lh[0]) - float(rh[0])) * image_aspect
        hdy = float(lh[1]) - float(rh[1])
        pelvis_roll = (
            float(np.clip(-math.degrees(math.atan2(hdy, abs(hdx))), -22.0, 22.0))
            if abs(hdx) > 1e-3
            else 0.0
        )
        # De pie usar ladeo suave de pelvis; al tumbarse o hacer acrobacias seguir el ángulo 360° real.
        acro_blend = float(np.clip((abs(torso_roll_deg) - 20.0) / 18.0, 0.0, 1.0))
        hip_roll_deg = (1.0 - acro_blend) * pelvis_roll + acro_blend * torso_roll_deg

    lower_confs = [float(vis[i]) for i in (LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)]
    lower_blend = 1.0 if (has_hips and knees_vis >= 1) else 0.0
    mode = (
        PostureMode.FULL_BODY
        if lower_blend > 0.5
        else (PostureMode.UPPER_BODY if has_shoulders else PostureMode.NONE)
    )

    if acrobatic:
        # En acrobacias, dejar que la cabeza siga al pecho en vez de forzar roll mundial ±40°.
        head_euler = np.zeros((3,), dtype=np.float32)
        face_conf = 0.0
    else:
        head_euler, face_conf = _estimate_head_euler(pose_2d, image_aspect, yaw_deg)

    blink = _pseudo_blink(ts)
    mouth_open = float(np.clip(track.mouth_open[local_idx], 0.0, 1.0)) if (valid and allow_mouth) else 0.0

    # Manos y dedos 3D detectados por HandLandmarker (desactivar IK en acrobacias invertidas).
    l_det = bool(
        (not acrobatic)
        and valid
        and track.left_hand_valid is not None
        and track.left_hand_world is not None
        and track.left_hand_image is not None
        and bool(track.left_hand_valid[local_idx])
    )
    r_det = bool(
        (not acrobatic)
        and valid
        and track.right_hand_valid is not None
        and track.right_hand_world is not None
        and track.right_hand_image is not None
        and bool(track.right_hand_valid[local_idx])
    )
    l_world = track.left_hand_world[local_idx] if l_det else _ZERO_HAND_WORLD  # type: ignore[index]
    l_image = track.left_hand_image[local_idx] if l_det else _ZERO_HAND_IMAGE  # type: ignore[index]
    l_open = (
        float(track.left_hand_openness[local_idx])
        if (l_det and track.left_hand_openness is not None)
        else 0.5
    )
    r_world = track.right_hand_world[local_idx] if r_det else _ZERO_HAND_WORLD  # type: ignore[index]
    r_image = track.right_hand_image[local_idx] if r_det else _ZERO_HAND_IMAGE  # type: ignore[index]
    r_open = (
        float(track.right_hand_openness[local_idx])
        if (r_det and track.right_hand_openness is not None)
        else 0.5
    )

    posture = PostureState(
        mode=mode,
        lower_body_blend=lower_blend,
        body_yaw_deg=yaw_deg,
        hip_yaw_deg=yaw_deg,
        hip_roll_deg=hip_roll_deg,
        torso_twist_deg=0.0,
        hip_sway=0.0,
        hip_center_xy=(cx, cy),
        hips_visible=has_hips,
        upper_confidence=float(min(vis[LEFT_SHOULDER], vis[RIGHT_SHOULDER])) if has_shoulders else 0.0,
        lower_confidence=float(np.mean(lower_confs)) if lower_confs else 0.0,
    )

    return TrackingFrame(
        timestamp_s=ts,
        pose_detected=has_shoulders,
        face_detected=bool(face_conf >= 0.30 and abs(yaw_deg) <= 48.0),
        left_hand_detected=l_det,
        right_hand_detected=r_det,
        pose_world=world,
        pose_image=pose_img,
        pose_visibility=vis,
        left_hand_world=l_world,
        left_hand_image=l_image,
        right_hand_world=r_world,
        right_hand_image=r_image,
        left_hand_openness=l_open,
        right_hand_openness=r_open,
        face_image=_ZERO_FACE,
        face_blendshapes={
            "jawOpen": mouth_open,
            "eyeBlinkLeft": blink,
            "eyeBlinkRight": blink,
            "mouthSmileLeft": 0.0,
            "mouthSmileRight": 0.0,
        },
        mic_mouth_open=mouth_open,
        mouth_open_effective=mouth_open,
        head_rotation_matrix=None,
        head_euler_deg=head_euler,
        gaze_xy=(0.0, 0.0),
        posture=posture,
        face_pose_confidence=face_conf,
        image_aspect=image_aspect,
    )
