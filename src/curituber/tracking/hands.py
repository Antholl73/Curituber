"""Submódulo de seguimiento de manos 3D y emparejamiento robusto ante cruces."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from curituber.core.filters import LIMB_D_CUTOFF, VectorOneEuroFilter
from curituber.core.topology import (
    FINGERTIP_INDICES,
    HAND_LANDMARK_COUNT,
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from curituber.tracking.joined_hands import JoinedHands, JoinMode, match_wrists


def estimate_hand_openness(hand_world: np.ndarray) -> float:
    """Calcula apertura aproximada de la mano en [0, 1] usando escala de palma y puntas."""
    wrist = hand_world[0]
    palm_size = float(np.linalg.norm(hand_world[9] - wrist))
    if palm_size < 1e-4:
        return 0.0

    tip_dists = [float(np.linalg.norm(hand_world[idx] - wrist)) for idx in FINGERTIP_INDICES]
    ratio = (sum(tip_dists) / len(tip_dists)) / palm_size
    return float(np.clip((ratio - 1.05) / 0.85, 0.0, 1.0))


def _handedness_info(
    hand_result: mp_vision.HandLandmarkerResult,
    idx: int,
) -> tuple[str | None, float]:
    """Devuelve (lado_esperado, confianza [0..1]) según clasificación MediaPipe."""
    if idx < len(hand_result.handedness) and hand_result.handedness[idx]:
        cat = hand_result.handedness[idx][0]
        label = str(getattr(cat, "category_name", "")).lower()
        score = float(getattr(cat, "score", 0.75) or 0.75)
        conf = float(np.clip(score, 0.0, 1.0))
        # En MediaPipe >= 1.3 la etiqueta es anatómica sobre la imagen recibida, igual que en Pose
        # ("Left" <-> LEFT_WRIST). El espejo no influye: ambos modelos ven el mismo frame.
        if label in ("left", "right"):
            return label, conf
    return None, 0.5


def _palm_forearm_alignment_cost(
    lms: list,
    wx: float,
    wy: float,
    el_pt: np.ndarray,
) -> float:
    """Penaliza si el eje codo->muñeca apunta en sentido opuesto al eje muñeca->palma."""
    if len(lms) <= 9:
        return 0.0
    pdx = float(lms[9].x) - wx
    pdy = float(lms[9].y) - wy
    plen = math.hypot(pdx, pdy)
    fdx = wx - float(el_pt[0])
    fdy = wy - float(el_pt[1])
    flen = math.hypot(fdx, fdy)
    if plen < 1e-4 or flen < 1e-4:
        return 0.0
    dot = (pdx * fdx + pdy * fdy) / (plen * flen)
    return 0.050 * max(0.0, 0.35 - dot)


def _pair_assignment_cost(
    lms: list,
    expected_side: str | None,
    hand_conf: float,
    side: str,
    pose_ok: bool,
    pose_pt: np.ndarray,
    elbow_ok: bool,
    elbow_pt: np.ndarray,
    prev_pt: tuple[float, float] | None,
    *,
    in_cross_zone: bool = False,
) -> float | None:
    """Calcula costo de asignar una detección al lado izquierdo o derecho."""
    wx, wy = float(lms[0].x), float(lms[0].y)
    pose_d2 = (wx - float(pose_pt[0])) ** 2 + (wy - float(pose_pt[1])) ** 2 if pose_ok else None
    prev_d2 = (wx - prev_pt[0]) ** 2 + (wy - prev_pt[1]) ** 2 if prev_pt is not None else None
    el_d2 = (wx - float(elbow_pt[0])) ** 2 + (wy - float(elbow_pt[1])) ** 2 if elbow_ok else None

    pose_valid = pose_d2 is not None and pose_d2 <= 0.20
    prev_valid = prev_d2 is not None and prev_d2 <= 0.18
    # El codo solo habilita alcance amplio si faltan muñeca/previa; nunca penaliza distancia al cruzar.
    el_valid = el_d2 is not None and el_d2 <= 0.36
    if not (pose_valid or prev_valid or el_valid):
        return None

    pose_w, prev_w = (0.38, 0.62) if in_cross_zone else (0.68, 0.32)
    total_w = 0.0
    weighted_d2 = 0.0
    if pose_d2 is not None:
        weighted_d2 += pose_w * pose_d2
        total_w += pose_w
    if prev_d2 is not None:
        weighted_d2 += prev_w * prev_d2
        total_w += prev_w
    score = weighted_d2 / total_w if total_w > 0.0 else float(el_d2 or 0.0)

    hand_penalty = 0.085 if in_cross_zone else 0.045
    if expected_side is not None and expected_side != side:
        score += hand_penalty * max(0.0, (hand_conf - 0.5) * 2.0)
    if elbow_ok:
        score += _palm_forearm_alignment_cost(lms, wx, wy, elbow_pt)
    return score


def _solve_optimal_pairings(
    n: int,
    costs: dict[tuple[int, str], float],
) -> tuple[int | None, int | None, set[int]]:
    """Resuelve asignación global mínima para hasta 2 manos sin caer en errores codiciosos."""
    if n == 2:
        c0_l, c1_r = costs.get((0, "left")), costs.get((1, "right"))
        c1_l, c0_r = costs.get((1, "left")), costs.get((0, "right"))
        best_pair: tuple[float, int | None, int | None] | None = None
        if c0_l is not None and c1_r is not None:
            cand = (c0_l + c1_r, 0, 1)
            best_pair = cand if best_pair is None or cand[0] < best_pair[0] else best_pair
        if c1_l is not None and c0_r is not None:
            cand = (c1_l + c0_r, 1, 0)
            best_pair = cand if best_pair is None or cand[0] < best_pair[0] else best_pair
        if best_pair is not None:
            return best_pair[1], best_pair[2], {0, 1}

    # Caso 1 mano (o solo 1 asignación válida en el par): elegir el menor costo global válido.
    best_single: tuple[float, int, str] | None = None
    for (idx, side), cost in costs.items():
        if best_single is None or cost < best_single[0]:
            best_single = (cost, idx, side)
    if best_single is None:
        return None, None, set()
    _, idx, side = best_single
    return (idx, None, {idx}) if side == "left" else (None, idx, {idx})


def assign_detected_hands(
    hand_result: mp_vision.HandLandmarkerResult,
    pose_detected: bool,
    pose_image: np.ndarray,
    pose_visibility: np.ndarray,
    *,
    prev_left_wrist: tuple[float, float] | None = None,
    prev_right_wrist: tuple[float, float] | None = None,
) -> tuple[int | None, int | None]:
    """Asocia cada mano a izq/der con costo global 2x2, antebrazo, velocidad previa y lateralidad."""
    n = len(hand_result.hand_landmarks)
    if n == 0:
        return None, None

    left_wrist_ok = pose_detected and float(pose_visibility[LEFT_WRIST]) >= 0.35
    right_wrist_ok = pose_detected and float(pose_visibility[RIGHT_WRIST]) >= 0.35
    left_elbow_ok = pose_detected and float(pose_visibility[LEFT_ELBOW]) >= 0.35
    right_elbow_ok = pose_detected and float(pose_visibility[RIGHT_ELBOW]) >= 0.35

    lw, rw = pose_image[LEFT_WRIST], pose_image[RIGHT_WRIST]
    le, re = pose_image[LEFT_ELBOW], pose_image[RIGHT_ELBOW]

    left_idx: int | None = None
    right_idx: int | None = None
    used: set[int] = set()

    has_anchor = (
        left_wrist_ok
        or right_wrist_ok
        or left_elbow_ok
        or right_elbow_ok
        or prev_left_wrist is not None
        or prev_right_wrist is not None
    )
    pose_cross = left_wrist_ok and right_wrist_ok and (
        abs(float(lw[0]) - float(rw[0])) < 0.14 or float(lw[0]) < float(rw[0])
    )
    prev_cross = (
        prev_left_wrist is not None
        and prev_right_wrist is not None
        and (
            abs(prev_left_wrist[0] - prev_right_wrist[0]) < 0.14
            or prev_left_wrist[0] < prev_right_wrist[0]
        )
    )
    in_cross_zone = pose_cross or prev_cross

    if has_anchor:
        costs: dict[tuple[int, str], float] = {}
        for idx, lms in enumerate(hand_result.hand_landmarks):
            expected_side, conf = _handedness_info(hand_result, idx)
            for side, p_ok, p_pt, e_ok, e_pt, prv in (
                ("left", left_wrist_ok, lw, left_elbow_ok, le, prev_left_wrist),
                ("right", right_wrist_ok, rw, right_elbow_ok, re, prev_right_wrist),
            ):
                cost = _pair_assignment_cost(
                    lms,
                    expected_side,
                    conf,
                    side,
                    p_ok,
                    p_pt,
                    e_ok,
                    e_pt,
                    prv,
                    in_cross_zone=in_cross_zone,
                )
                if cost is not None:
                    costs[(idx, side)] = cost

        left_idx, right_idx, used = _solve_optimal_pairings(n, costs)
        if len(used) == n:
            return left_idx, right_idx

    # Respaldo con lateralidad para manos sin asociación previa/Pose.
    for idx in range(n):
        if idx in used:
            continue
        expected_side, _ = _handedness_info(hand_result, idx)
        if expected_side == "left" and left_idx is None:
            left_idx = idx
        elif expected_side == "right" and right_idx is None:
            right_idx = idx
        elif left_idx is None:
            left_idx = idx
        elif right_idx is None:
            right_idx = idx
    return left_idx, right_idx


class _SingleHandGuard:
    """Evita que una única mano visible salte al otro brazo por unos pocos frames ambiguos.

    Con la otra muñeca oculta, la mano que cruza pasa junto al codo contrario y el costo por frame
    puede preferir ese lado; el cambio solo se acepta si se repite varios frames seguidos.
    """

    CONFIRM_FRAMES = 4
    MAX_STEP = 0.15  # Distancia máxima a la trayectoria previa para considerarla la misma mano.
    MIN_GAP = 0.08  # Ventaja mínima frente al otro lado; si ambos están cerca, es ambiguo.

    def __init__(self) -> None:
        self._streak = 0

    def reset(self) -> None:
        self._streak = 0

    def resolve(
        self,
        wrist_xy: tuple[float, float],
        proposed: tuple[int | None, int | None],
        prev_left: tuple[float, float] | None,
        prev_right: tuple[float, float] | None,
    ) -> tuple[int | None, int | None]:
        """Devuelve la asignación (izq, der) confirmada para la única detección (índice 0)."""
        dist_l = math.dist(wrist_xy, prev_left) if prev_left is not None else math.inf
        dist_r = math.dist(wrist_xy, prev_right) if prev_right is not None else math.inf
        nearest = min(dist_l, dist_r)
        if nearest > self.MAX_STEP or abs(dist_l - dist_r) < self.MIN_GAP:
            self._streak = 0
            return proposed

        continuing: tuple[int | None, int | None] = (0, None) if dist_l < dist_r else (None, 0)
        if proposed == continuing:
            self._streak = 0
            return continuing

        self._streak += 1
        if self._streak >= self.CONFIRM_FRAMES:
            self._streak = 0
            return proposed
        return continuing


@dataclass
class HandsOutput:
    """Resultado suavizado de ambas manos."""

    left_detected: bool
    right_detected: bool
    left_world: np.ndarray
    left_image: np.ndarray
    right_world: np.ndarray
    right_image: np.ndarray
    left_openness: float
    right_openness: float
    # True solo si la mano se vio en este frame (False = retenida por Hold o ausente).
    left_live: bool = False
    right_live: bool = False


class _HandSlot:
    """Buffers, filtros ágiles, predicción de velocidad y Hold temporal para una mano."""

    HOLD_WINDOW_S = 0.22

    def __init__(self) -> None:
        self._world_filter = VectorOneEuroFilter(
            (HAND_LANDMARK_COUNT, 3), min_cutoff=1.2, beta=2.4, d_cutoff=LIMB_D_CUTOFF
        )
        self._image_filter = VectorOneEuroFilter(
            (HAND_LANDMARK_COUNT, 2), min_cutoff=1.4, beta=7.5, d_cutoff=LIMB_D_CUTOFF
        )
        self.raw_world = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
        self.raw_image = np.zeros((HAND_LANDMARK_COUNT, 2), dtype=np.float32)
        self._smooth_world = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
        self._smooth_image = np.zeros((HAND_LANDMARK_COUNT, 2), dtype=np.float32)
        self._hold_image = np.zeros((HAND_LANDMARK_COUNT, 2), dtype=np.float32)
        # Última forma vista de verdad (imagen relativa a la muñeca), para cuando se ocluye.
        self._shape_world = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
        self._shape_image = np.zeros((HAND_LANDMARK_COUNT, 2), dtype=np.float32)
        self._has_valid = False
        self.live = False
        self._last_valid_ts = -1e9
        self._last_openness = 0.0
        self._vel_xy = (0.0, 0.0)

    def _coasted_offset_xy(self, elapsed_s: float) -> tuple[float, float]:
        """Desplazamiento amortiguado de muñeca durante cortes breves o entre frames rápidos."""
        dt = max(0.0, min(elapsed_s, self.HOLD_WINDOW_S))
        if dt <= 0.0 or (abs(self._vel_xy[0]) < 1e-4 and abs(self._vel_xy[1]) < 1e-4):
            return 0.0, 0.0
        tau = 0.075
        scale = tau * (1.0 - math.exp(-dt / tau))
        dx = float(np.clip(self._vel_xy[0] * scale, -0.14, 0.14))
        dy = float(np.clip(self._vel_xy[1] * scale, -0.14, 0.14))
        wx = float(self._smooth_image[0, 0])
        wy = float(self._smooth_image[0, 1])
        # Limitar el desplazamiento respecto al borde para no empujar la muñeca fuera de cuadro.
        dx = min(max(dx, 0.02 - wx), 0.98 - wx) if 0.02 <= wx <= 0.98 else 0.0
        dy = min(max(dy, 0.02 - wy), 0.98 - wy) if 0.02 <= wy <= 0.98 else 0.0
        return dx, dy

    def predict_wrist_xy(self, ts_s: float) -> tuple[float, float] | None:
        """Proyecta suavemente la posición esperada de muñeca en movimientos rápidos o cruces."""
        if not self._has_valid:
            return None
        dx, dy = self._coasted_offset_xy(ts_s - self._last_valid_ts)
        px = float(np.clip(self._smooth_image[0, 0] + dx, 0.0, 1.0))
        py = float(np.clip(self._smooth_image[0, 1] + dy, 0.0, 1.0))
        return px, py

    def reset(self) -> tuple[bool, np.ndarray, np.ndarray, float]:
        self._world_filter.reset()
        self._image_filter.reset()
        self._has_valid = False
        self.live = False
        self._last_valid_ts = -1e9
        self._last_openness = 0.0
        self._vel_xy = (0.0, 0.0)
        return False, self.raw_world, self.raw_image, 0.0

    def _apply_raw(self, ts_s: float) -> tuple[bool, np.ndarray, np.ndarray, float]:
        """Suaviza los buffers crudos actuales, actualiza velocidad y marca detección activa."""
        self.live = True
        prev_x = float(self._smooth_image[0, 0])
        prev_y = float(self._smooth_image[0, 1])
        smooth_world = self._world_filter(self.raw_world, ts_s)
        smooth_image = self._image_filter(self.raw_image, ts_s)
        np.copyto(self._smooth_world, smooth_world)
        np.copyto(self._smooth_image, smooth_image)

        dt = ts_s - self._last_valid_ts
        if self._has_valid and 0.004 <= dt <= 0.18:
            vx = float(np.clip((self._smooth_image[0, 0] - prev_x) / dt, -4.0, 4.0))
            vy = float(np.clip((self._smooth_image[0, 1] - prev_y) / dt, -4.0, 4.0))
            self._vel_xy = (0.45 * self._vel_xy[0] + 0.55 * vx, 0.45 * self._vel_xy[1] + 0.55 * vy)
        else:
            self._vel_xy = (0.0, 0.0)

        self._has_valid = True
        self._last_valid_ts = float(ts_s)
        self._last_openness = estimate_hand_openness(self._smooth_world)
        return True, self._smooth_world, self._smooth_image, self._last_openness

    @property
    def has_shape(self) -> bool:
        return self._has_valid

    @property
    def wrist_xy(self) -> tuple[float, float]:
        return float(self._smooth_image[0, 0]), float(self._smooth_image[0, 1])

    def turn_deg(self, hand_result: mp_vision.HandLandmarkerResult, idx: int) -> float:
        """Ángulo entre la dirección de una detección y la última forma fiable de esta mano."""
        if not self._has_valid or idx >= len(hand_result.hand_world_landmarks):
            return 0.0
        lms = hand_result.hand_world_landmarks[idx]
        seen = [getattr(lms[9], axis) - getattr(lms[0], axis) for axis in ("x", "y", "z")]
        kept = [float(v) for v in self._shape_world[9] - self._shape_world[0]]
        norm = math.hypot(*seen) * math.hypot(*kept)
        if norm < 1e-8:
            return 0.0
        cos = sum(a * b for a, b in zip(seen, kept, strict=True)) / norm
        return math.degrees(math.acos(min(1.0, max(-1.0, cos))))

    def hold_at(
        self, wrist_xy: tuple[float, float], ts_s: float, live: bool
    ) -> tuple[bool, np.ndarray, np.ndarray, float]:
        """Conserva la última forma fiable y solo traslada la mano a `wrist_xy`."""
        np.copyto(self.raw_world, self._shape_world)
        np.add(self._shape_image, wrist_xy, out=self.raw_image)
        result = self._apply_raw(ts_s)
        self.live = live
        return result

    def mirror_shape(self, other: _HandSlot) -> None:
        """Adopta la forma de la otra mano reflejada, como dos palmas enfrentadas."""
        for shape, source in (
            (self._shape_world, other._shape_world),
            (self._shape_image, other._shape_image),
        ):
            np.copyto(shape, source)
            shape[:, 0] *= -1.0

    def update(
        self,
        hand_result: mp_vision.HandLandmarkerResult | None,
        idx: int | None,
        ts_s: float,
    ) -> tuple[bool, np.ndarray, np.ndarray, float]:
        if hand_result is None or idx is None:
            self.live = False
            elapsed = ts_s - self._last_valid_ts
            if self._has_valid and elapsed <= self.HOLD_WINDOW_S:
                dx, dy = self._coasted_offset_xy(elapsed)
                if dx != 0.0 or dy != 0.0:
                    np.copyto(self._hold_image, self._smooth_image)
                    self._hold_image[:, 0] += dx
                    self._hold_image[:, 1] += dy
                    return True, self._smooth_world, self._hold_image, self._last_openness
                return True, self._smooth_world, self._smooth_image, self._last_openness
            return self.reset()

        img_lms = hand_result.hand_landmarks[idx]
        has_world = idx < len(hand_result.hand_world_landmarks)
        wld_lms = hand_result.hand_world_landmarks[idx] if has_world else img_lms
        for j in range(HAND_LANDMARK_COUNT):
            wl = wld_lms[j]
            il = img_lms[j]
            self.raw_world[j, 0] = wl.x
            self.raw_world[j, 1] = wl.y
            self.raw_world[j, 2] = wl.z
            self.raw_image[j, 0] = il.x
            self.raw_image[j, 1] = il.y

        result = self._apply_raw(ts_s)
        np.copyto(self._shape_world, self._smooth_world)
        np.subtract(self._smooth_image, self._smooth_image[0], out=self._shape_image)
        return result


def _visible_wrists(
    pose_detected: bool, pose_image: np.ndarray, pose_visibility: np.ndarray
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Muñecas de Pose (izq, der) si ambas son visibles."""
    if not pose_detected or min(pose_visibility[LEFT_WRIST], pose_visibility[RIGHT_WRIST]) < 0.35:
        return None
    (lx, ly), (rx, ry) = pose_image[LEFT_WRIST], pose_image[RIGHT_WRIST]
    return (float(lx), float(ly)), (float(rx), float(ry))


class HandTracker:
    """Envuelve MediaPipe HandLandmarker con inferencia separada, Hold temporal y anti-cruce."""

    def __init__(self, model_path: Path) -> None:
        opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(opts)
        self._left = _HandSlot()
        self._right = _HandSlot()
        self._single_guard = _SingleHandGuard()
        self._joined = JoinedHands()

    def reset(self) -> HandsOutput:
        self._single_guard.reset()
        self._joined.reset()
        l_det, l_w, l_i, l_o = self._left.reset()
        r_det, r_w, r_i, r_o = self._right.reset()
        return HandsOutput(l_det, r_det, l_w, l_i, r_w, r_i, l_o, r_o)

    def infer_raw(self, mp_image: mp.Image, ts_ms: int) -> mp_vision.HandLandmarkerResult:
        """Ejecuta detección cruda de manos en MediaPipe sin tocar los filtros."""
        return self._detector.detect_for_video(mp_image, ts_ms)

    def stabilize(
        self,
        res: mp_vision.HandLandmarkerResult | None,
        ts_s: float,
        pose_detected: bool,
        pose_image: np.ndarray,
        pose_visibility: np.ndarray,
        aspect: float = 4.0 / 3.0,
    ) -> HandsOutput:
        """Empareja, suaviza y aplica Hold breve sobre una lectura cruda de manos."""
        if res is None:
            self._single_guard.reset()
            self._joined.reset()
            return self._output(
                self._left.update(None, None, ts_s), self._right.update(None, None, ts_s)
            )

        detected = [(float(lms[0].x), float(lms[0].y)) for lms in res.hand_landmarks]
        left_idx, right_idx = self._assign(
            res, detected, ts_s, pose_detected, pose_image, pose_visibility
        )
        pose_wrists = _visible_wrists(pose_detected, pose_image, pose_visibility)
        held_wrists = (
            (self._left.wrist_xy, self._right.wrist_xy)
            if self._left.has_shape and self._right.has_shape
            else None
        )
        shoulders = pose_image[LEFT_SHOULDER] - pose_image[RIGHT_SHOULDER]
        seen = self._left if left_idx is not None else self._right

        mode = self._joined.update(
            ts_s,
            detected,
            pose_wrists,
            held_wrists,
            shoulder_width=math.hypot(float(shoulders[0]), float(shoulders[1]) / aspect),
            aspect=aspect,
            turn_deg=seen.turn_deg(res, 0) if len(detected) == 1 else 0.0,
        )
        if mode is JoinMode.NORMAL:
            return self._output(
                self._left.update(res, left_idx, ts_s), self._right.update(res, right_idx, ts_s)
            )

        idx = left_idx if left_idx is not None else right_idx
        hidden = self._right if seen is self._left else self._left
        if idx is not None and (
            mode is JoinMode.MIRROR or not (seen.has_shape or hidden.has_shape)
        ):
            seen.update(res, idx, ts_s)
            hidden.mirror_shape(seen)
        elif not hidden.has_shape:
            hidden.mirror_shape(seen)
        elif not seen.has_shape:
            seen.mirror_shape(hidden)

        if pose_wrists is not None and held_wrists is not None:
            left_xy, right_xy = match_wrists(pose_wrists, held_wrists)
        else:
            left_xy, right_xy = pose_wrists or held_wrists or (seen.wrist_xy, seen.wrist_xy)
        if pose_wrists is None and idx is not None:
            # Sin Pose, ambas manos acompañan a la única que se ve.
            (sx, sy), (x, y) = seen.wrist_xy, detected[idx]
            left_xy, right_xy = (
                (wx + x - sx, wy + y - sy) for wx, wy in (left_xy, right_xy)
            )
        live = idx is not None
        return self._output(
            self._left.hold_at(left_xy, ts_s, live), self._right.hold_at(right_xy, ts_s, live)
        )

    def _assign(
        self,
        res: mp_vision.HandLandmarkerResult,
        detected: list[tuple[float, float]],
        ts_s: float,
        pose_detected: bool,
        pose_image: np.ndarray,
        pose_visibility: np.ndarray,
    ) -> tuple[int | None, int | None]:
        """Índices (izq, der) de las detecciones, confirmando los cambios de lado dudosos."""
        prev_left = self._left.predict_wrist_xy(ts_s)
        prev_right = self._right.predict_wrist_xy(ts_s)
        pair = assign_detected_hands(
            res,
            pose_detected,
            pose_image,
            pose_visibility,
            prev_left_wrist=prev_left,
            prev_right_wrist=prev_right,
        )
        if len(detected) == 1:
            return self._single_guard.resolve(detected[0], pair, prev_left, prev_right)
        self._single_guard.reset()
        return pair

    def _output(
        self,
        left: tuple[bool, np.ndarray, np.ndarray, float],
        right: tuple[bool, np.ndarray, np.ndarray, float],
    ) -> HandsOutput:
        l_det, l_w, l_i, l_o = left
        r_det, r_w, r_i, r_o = right
        return HandsOutput(
            l_det, r_det, l_w, l_i, r_w, r_i, l_o, r_o, self._left.live, self._right.live
        )

    def detect(
        self,
        mp_image: mp.Image,
        ts_ms: int,
        ts_s: float,
        pose_detected: bool,
        pose_image: np.ndarray,
        pose_visibility: np.ndarray,
    ) -> HandsOutput:
        res = self.infer_raw(mp_image, ts_ms)
        return self.stabilize(res, ts_s, pose_detected, pose_image, pose_visibility)

    def close(self) -> None:
        self._detector.close()
