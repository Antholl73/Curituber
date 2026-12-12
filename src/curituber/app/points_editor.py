"""Editor visual estable y de alta precisión para puntos de cuerpo, manos y boca."""

from __future__ import annotations

import math

import cv2
import glfw
import numpy as np

from curituber.avatar.pose_points import (
    EDITABLE_POINTS,
    FACE_EDITABLE_POINTS,
    FACE_POINT_MAP,
    HAND_EDITABLE_POINTS,
    HAND_POINT_MAP,
    ManualPoints,
)
from curituber.render.video_quad import TexturedQuadRenderer
from curituber.render.window import GlfwWindow

_MIN_VIEW, _MAX_VIEW = 640, 1100  # Lado mayor inicial de la ventana, en píxeles
_BACKDROP = 44.0  # Fondo neutro oscuro para contrastar siluetas claras y oscuras
_PICK_RADIUS = 0.04  # Radio por defecto en [0..1] para pruebas sin pantalla
_SCREEN_PICK_PX = 22.0  # Radio de agarre en píxeles reales de pantalla (constante en cualquier zoom)
_SCREEN_ZOOM_PICK_PX = 26.0
_MIN_ZOOM_VH = 0.05
_MODES = ("body", "left_hand", "right_hand", "face")
_MODE_LABELS = {
    "body": "Cuerpo",
    "left_hand": "Mano izq (11 pts)",
    "right_hand": "Mano der (11 pts)",
    "face": "Cara (boca · clic der=ausente)",
}
_BONES = (
    ("nariz", "menton"),
    ("hombro izq", "hombro der"),
    ("hombro izq", "codo izq"),
    ("codo izq", "muneca izq"),
    ("hombro der", "codo der"),
    ("codo der", "muneca der"),
    ("hombro izq", "cadera izq"),
    ("hombro der", "cadera der"),
    ("cadera izq", "cadera der"),
    ("cadera izq", "rodilla izq"),
    ("rodilla izq", "tobillo izq"),
    ("cadera der", "rodilla der"),
    ("rodilla der", "tobillo der"),
)
_DEFAULT_FIGURE: dict[str, tuple[float, float]] = {
    "nariz": (0.50, 0.15),
    "menton": (0.50, 0.21),
    "hombro izq": (0.60, 0.27),
    "hombro der": (0.40, 0.27),
    "codo izq": (0.67, 0.40),
    "codo der": (0.33, 0.40),
    "muneca izq": (0.72, 0.52),
    "muneca der": (0.28, 0.52),
    "cadera izq": (0.56, 0.53),
    "cadera der": (0.44, 0.53),
    "rodilla izq": (0.57, 0.73),
    "rodilla der": (0.43, 0.73),
    "tobillo izq": (0.57, 0.92),
    "tobillo der": (0.43, 0.92),
}
# Plantilla anatómica relativa a (along, across) del antebrazo en fracciones de `flen`.
_HAND_TEMPLATE: dict[tuple[str, str], tuple[float, float]] = {
    ("Thumb", "base"): (0.11, 0.13),
    ("Thumb", "mid"): (0.27, 0.24),
    ("Thumb", "tip"): (0.42, 0.30),
    ("Index", "base"): (0.31, 0.12),
    ("Index", "tip"): (0.61, 0.15),
    ("Middle", "base"): (0.33, 0.03),
    ("Middle", "tip"): (0.66, 0.03),
    ("Ring", "base"): (0.31, -0.05),
    ("Ring", "tip"): (0.60, -0.07),
    ("Pinky", "base"): (0.27, -0.13),
    ("Pinky", "tip"): (0.50, -0.17),
}
_SHORT_HAND_LABELS: dict[str, str] = {
    "muneca": "mun",
    "base pulgar": "b.pul",
    "medio pulgar": "m.pul",
    "pulgar": "pul",
    "base indice": "b.ind",
    "indice": "ind",
    "base medio": "b.med",
    "medio": "med",
    "base anular": "b.anu",
    "anular": "anu",
    "base menique": "b.men",
    "menique": "men",
}

ViewBox = tuple[float, float, float, float]


def _clamp01(val: float) -> float:
    return min(1.0, max(0.0, float(val)))


def _hand_basis(
    elbow: tuple[float, float], wrist: tuple[float, float], side: str
) -> tuple[float, float, float, float, float]:
    """Devuelve `(flen, ux, uy, px, py)` en coords de imagen acotado a escala real de mano."""
    dx, dy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    raw_len = math.hypot(dx, dy)
    if raw_len < 1e-4:
        ux, uy = (0.35 if side == "left" else -0.35), 0.937
    else:
        ux, uy = dx / raw_len, dy / raw_len
    flen = float(np.clip(raw_len, 0.04, 0.15))
    s = 1.0 if side == "left" else -1.0
    px, py = s * uy, -s * ux
    return flen, ux, uy, px, py


def _default_hand_point(
    elbow: tuple[float, float],
    wrist: tuple[float, float],
    side: str,
    fname: str,
    role: str,
    tip: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Coloca un punto orientativo de dedo junto a la muñeca (sin salir disparado lejos)."""
    flen, ux, uy, px, py = _hand_basis(elbow, wrist, side)
    if tip is not None and role != "tip":
        rx, ry = tip[0] - wrist[0], tip[1] - wrist[1]
        if math.hypot(rx, ry) <= 0.20:
            al = rx * ux + ry * uy
            ac = rx * px + ry * py
            if fname == "Thumb":
                if role == "base":
                    t_al, t_ac = max(0.05 * flen, 0.25 * al), max(0.07 * flen, 0.45 * ac)
                else:
                    t_al, t_ac = 0.58 * al, 0.74 * ac
            else:
                t_al, t_ac = 0.48 * al, 0.80 * ac
            fx = wrist[0] + t_al * ux + t_ac * px
            fy = wrist[1] + t_al * uy + t_ac * py
            return _clamp01(fx), _clamp01(fy)

    al_f, ac_f = _HAND_TEMPLATE[(fname, role)]
    fx = wrist[0] + flen * (al_f * ux + ac_f * px)
    fy = wrist[1] + flen * (al_f * uy + ac_f * py)
    return _clamp01(fx), _clamp01(fy)


def _hand_edges(suffix: str) -> tuple[tuple[str, str], ...]:
    """Cadenas óseas de mano + arco de nudillos para ver exactamente el límite de la palma."""
    w = f"muneca {suffix}"
    return (
        (w, f"base pulgar {suffix}"),
        (f"base pulgar {suffix}", f"medio pulgar {suffix}"),
        (f"medio pulgar {suffix}", f"pulgar {suffix}"),
        (w, f"base indice {suffix}"),
        (f"base indice {suffix}", f"indice {suffix}"),
        (w, f"base medio {suffix}"),
        (f"base medio {suffix}", f"medio {suffix}"),
        (w, f"base anular {suffix}"),
        (f"base anular {suffix}", f"anular {suffix}"),
        (w, f"base menique {suffix}"),
        (f"base menique {suffix}", f"menique {suffix}"),
        (f"base indice {suffix}", f"base medio {suffix}"),
        (f"base medio {suffix}", f"base anular {suffix}"),
        (f"base anular {suffix}", f"base menique {suffix}"),
    )


def _estimate_missing_body_positions(points: ManualPoints) -> dict[str, tuple[float, float]]:
    """Ancla puntos de cuerpo faltantes alrededor de los sí detectados (útil en hojas 4 vistas)."""
    detected = [(n, points[n]) for n in EDITABLE_POINTS if points.get(n) is not None]
    if not detected:
        return dict(_DEFAULT_FIGURE)

    # Estimar traslación y escala lineal entre _DEFAULT_FIGURE y los puntos sí detectados.
    src_xs = np.array([_DEFAULT_FIGURE[n][0] for n, _ in detected], dtype=np.float64)
    src_ys = np.array([_DEFAULT_FIGURE[n][1] for n, _ in detected], dtype=np.float64)
    dst_xs = np.array([p[0] for _, p in detected if p is not None], dtype=np.float64)
    dst_ys = np.array([p[1] for _, p in detected if p is not None], dtype=np.float64)

    sx_span = float(src_xs.max() - src_xs.min())
    sy_span = float(src_ys.max() - src_ys.min())
    scale_x = float(np.clip((dst_xs.max() - dst_xs.min()) / sx_span, 0.18, 1.4)) if sx_span > 0.04 else 1.0
    scale_y = float(np.clip((dst_ys.max() - dst_ys.min()) / sy_span, 0.35, 1.4)) if sy_span > 0.08 else 1.0
    if sx_span <= 0.04 and sy_span > 0.08:
        scale_x = min(scale_x, scale_y)

    cx_src, cy_src = float(src_xs.mean()), float(src_ys.mean())
    cx_dst, cy_dst = float(dst_xs.mean()), float(dst_ys.mean())

    out: dict[str, tuple[float, float]] = {}
    for n in EDITABLE_POINTS:
        raw = points.get(n)
        if raw is not None:
            out[n] = (float(raw[0]), float(raw[1]))
        else:
            dx, dy = _DEFAULT_FIGURE[n]
            px = cx_dst + (dx - cx_src) * scale_x
            py = cy_dst + (dy - cy_src) * scale_y
            out[n] = (_clamp01(px), _clamp01(py))
    return out


class PointsModel:
    """Estado estable del editor: cámara bloqueada en zoom, paneo manual y arrastre sin saltos."""

    def __init__(self, points: ManualPoints, *, image_aspect: float = 1.0) -> None:
        self.mode: str = "body"
        self._image_aspect = max(0.2, float(image_aspect))
        self._view_aspect = self._image_aspect
        self.position = _estimate_missing_body_positions(points)
        self.hidden = {n for n in EDITABLE_POINTS if points.get(n) is None}

        # Si "menton" falta (puntos guardados antiguos), colocarlo entre nariz y hombros.
        if "menton" in self.hidden and points.get("nariz") is not None:
            nx, ny = self.position["nariz"]
            shs = [self.position[k] for k in ("hombro izq", "hombro der") if k not in self.hidden]
            sh_y = sum(p[1] for p in shs) / len(shs) if shs else min(1.0, ny + 0.08)
            self.position["menton"] = (nx, ny + 0.65 * max(0.02, sh_y - ny))

        self._explicit_hands: set[str] = {n for n in HAND_EDITABLE_POINTS if n in points}
        self._place_hand_guides(points=points, only_hidden=False)

        self._explicit_face: set[str] = {n for n in FACE_EDITABLE_POINTS if n in points}
        for name in FACE_EDITABLE_POINTS:
            raw = points.get(name)
            if raw is not None:
                self.position[name] = raw
            else:
                self.hidden.add(name)
        self._place_face_guides(only_hidden=True)

        self._grabbed: str | None = None
        self._grab_offset: tuple[float, float] = (0.0, 0.0)
        self._was_right = False
        # Caja de cámara congelada: nunca cambia mientras arrastras un punto.
        self._view_box: ViewBox | None = None

    def _place_hand_guides(
        self,
        *,
        points: ManualPoints | None = None,
        side_filter: str | None = None,
        only_hidden: bool = True,
    ) -> None:
        tip_key = {
            (side, fname): key
            for key, (side, fname, role) in HAND_POINT_MAP.items()
            if role == "tip"
        }
        src = points or {}
        for name, (side, fname, role) in HAND_POINT_MAP.items():
            if side_filter is not None and side != side_filter:
                continue
            raw = src.get(name)
            if raw is not None:
                self.position[name] = raw
                continue
            if only_hidden and (name not in self.hidden or name in self._explicit_hands):
                continue
            el = self.position["codo izq" if side == "left" else "codo der"]
            wr = self.position["muneca izq" if side == "left" else "muneca der"]
            saved_tip = src.get(tip_key[(side, fname)]) if points is not None else (
                None if tip_key[(side, fname)] in self.hidden else self.position.get(tip_key[(side, fname)])
            )
            self.position[name] = _default_hand_point(el, wr, side, fname, role, tip=saved_tip)
            self.hidden.add(name)

    def _place_face_guides(self, *, only_hidden: bool = True) -> None:
        if only_hidden and ("boca" not in self.hidden or "boca" in self._explicit_face):
            return
        nx, ny = self.position["nariz"]
        _, cy = self.position["menton"]
        face_h = max(0.025, cy - ny)
        self.position["boca"] = (nx, _clamp01(ny + 0.44 * face_h))

    def _aspect_ratio(self, aspect: float | None = None) -> float:
        view_asp = max(0.25, float(aspect if aspect is not None else self._view_aspect))
        return view_asp / max(0.2, self._image_aspect)

    def _fit_box(self, cx: float, cy: float, half_y: float, aspect: float | None = None) -> ViewBox:
        """Calcula una caja `(x0, y0, vw, vh)` sin deformación 1:1 y dentro de `[0, 1]`."""
        ratio = self._aspect_ratio(aspect)
        vh = float(np.clip(2.0 * half_y, _MIN_ZOOM_VH, 1.0))
        vw = vh * ratio
        if vw > 1.0:
            vw = 1.0
            vh = float(np.clip(vw / max(0.15, ratio), _MIN_ZOOM_VH, 1.0))
        x0 = float(np.clip(cx - 0.5 * vw, 0.0, 1.0 - vw))
        y0 = float(np.clip(cy - 0.5 * vh, 0.0, 1.0 - vh))
        return (x0, y0, vw, vh)

    def _frame_mode_box(self, aspect: float | None = None) -> ViewBox | None:
        if self.mode == "body":
            return None
        if self.mode == "face":
            nx, ny = self.position["nariz"]
            _, cy = self.position["menton"]
            face_h = max(0.035, cy - ny)
            half_y = float(np.clip(2.0 * face_h, 0.08, 0.24))
            return self._fit_box(nx, ny + 0.12 * face_h, half_y, aspect)

        side = "left" if self.mode == "left_hand" else "right"
        el = self.position["codo izq" if side == "left" else "codo der"]
        wr = self.position["muneca izq" if side == "left" else "muneca der"]
        # Ignorar puntos atípicos muy lejanos para que un punto perdido no rompa el zoom.
        near_pts = [
            self.position[n]
            for n in self.active_points()
            if n not in self.hidden and math.hypot(self.position[n][0] - wr[0], self.position[n][1] - wr[1]) <= 0.24
        ]
        ratio = self._aspect_ratio(aspect)
        if len(near_pts) >= 3:
            xs = [p[0] for p in near_pts]
            ys = [p[1] for p in near_pts]
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            span_y = max((max(xs) - min(xs)) / max(0.2, ratio), max(ys) - min(ys))
            half_y = float(np.clip(0.85 * span_y, 0.08, 0.24))
        else:
            dx, dy = wr[0] - el[0], wr[1] - el[1]
            step = float(np.clip(math.hypot(dx, dy), 0.05, 0.15))
            ux, uy = (dx / max(1e-4, math.hypot(dx, dy)), dy / max(1e-4, math.hypot(dx, dy))) if math.hypot(dx, dy) > 1e-4 else (0.0, 1.0)
            cx, cy = wr[0] + 0.35 * step * ux, wr[1] + 0.35 * step * uy
            half_y = float(np.clip(1.35 * step, 0.08, 0.24))
        return self._fit_box(cx, cy, half_y, aspect)

    def set_aspect(self, image_aspect: float, view_aspect: float) -> None:
        """Actualiza relación de aspecto de la ventana preservando el centro del zoom actual."""
        old_ratio = self._aspect_ratio()
        self._image_aspect = max(0.2, float(image_aspect))
        self._view_aspect = max(0.2, float(view_aspect))
        new_ratio = self._aspect_ratio()
        if self._view_box is not None and abs(old_ratio - new_ratio) > 1e-3:
            vx, vy, vw, vh = self._view_box
            self._view_box = self._fit_box(vx + 0.5 * vw, vy + 0.5 * vh, 0.5 * vh, self._view_aspect)

    def cycle_mode(self) -> str:
        """Alterna entre cuerpo completo, zoom de manos y zoom de cara, fijando el encuadre una vez."""
        self._grabbed = None
        self.mode = _MODES[(_MODES.index(self.mode) + 1) % len(_MODES)]
        if self.mode == "left_hand":
            self._place_hand_guides(side_filter="left", only_hidden=True)
        elif self.mode == "right_hand":
            self._place_hand_guides(side_filter="right", only_hidden=True)
        elif self.mode == "face":
            self._place_face_guides(only_hidden=True)
        self._view_box = self._frame_mode_box()
        return self.mode

    def reset_view(self, aspect: float | None = None) -> None:
        """Re-centra el zoom del modo actual sin mover los puntos."""
        self._view_box = self._frame_mode_box(aspect)

    def regroup_active_points(self) -> None:
        """Trae de vuelta y ordena los puntos ocultos (o toda la mano en zoom) al sitio anatómico."""
        if self.mode in ("left_hand", "right_hand"):
            side = "left" if self.mode == "left_hand" else "right"
            el = self.position["codo izq" if side == "left" else "codo der"]
            wr = self.position["muneca izq" if side == "left" else "muneca der"]
            for name, (s, fname, role) in HAND_POINT_MAP.items():
                if s == side and name in self.hidden:
                    self.position[name] = _default_hand_point(el, wr, side, fname, role)
            self._view_box = self._frame_mode_box()
        elif self.mode == "face":
            self._explicit_face.discard("boca")
            self.hidden.discard("boca")
            self._place_face_guides(only_hidden=False)
            self._view_box = self._frame_mode_box()
        else:
            missing_src: ManualPoints = {
                n: None if n in self.hidden else self.position[n] for n in EDITABLE_POINTS
            }
            rebuilt = _estimate_missing_body_positions(missing_src)
            for n in EDITABLE_POINTS:
                if n in self.hidden:
                    self.position[n] = rebuilt[n]
            self._view_box = None

    def zoom_at(self, img_x: float, img_y: float, factor: float, aspect: float | None = None) -> None:
        """Acerca (`factor < 1`) o aleja (`factor > 1`) la cámara sobre `(img_x, img_y)`."""
        vx, vy, vw, vh = self.viewport(aspect)
        ratio = self._aspect_ratio(aspect)
        target_vh = float(np.clip(vh * factor, _MIN_ZOOM_VH, 1.0))
        if self.mode == "body" and target_vh >= 0.985 and factor > 1.0:
            self._view_box = None
            return
        target_vw = target_vh * ratio
        if target_vw > 1.0:
            if self.mode == "body" and factor > 1.0:
                self._view_box = None
                return
            target_vw = 1.0
            target_vh = float(np.clip(target_vw / max(0.15, ratio), _MIN_ZOOM_VH, 1.0))

        fx = float(np.clip((img_x - vx) / max(1e-6, vw), 0.0, 1.0))
        fy = float(np.clip((img_y - vy) / max(1e-6, vh), 0.0, 1.0))
        nx0 = float(np.clip(img_x - fx * target_vw, 0.0, 1.0 - target_vw))
        ny0 = float(np.clip(img_y - fy * target_vh, 0.0, 1.0 - target_vh))
        self._view_box = (nx0, ny0, target_vw, target_vh)

    def pan(self, dx: float, dy: float) -> None:
        """Desplaza el área visible sin modificar las posiciones de los puntos."""
        vx, vy, vw, vh = self.viewport()
        if vw >= 0.999 and vh >= 0.999:
            return
        nx0 = float(np.clip(vx + dx, 0.0, 1.0 - vw))
        ny0 = float(np.clip(vy + dy, 0.0, 1.0 - vh))
        self._view_box = (nx0, ny0, vw, vh)

    def active_points(self) -> tuple[str, ...]:
        if self.mode == "left_hand":
            return ("muneca izq", *(k for k, (s, _, _) in HAND_POINT_MAP.items() if s == "left"))
        if self.mode == "right_hand":
            return ("muneca der", *(k for k, (s, _, _) in HAND_POINT_MAP.items() if s == "right"))
        if self.mode == "face":
            return ("nariz", "menton", *FACE_EDITABLE_POINTS)
        return tuple(EDITABLE_POINTS)

    def viewport(self, aspect: float | None = None) -> ViewBox:
        """Caja `(x0, y0, w, h)` en [0..1] de la imagen visible (estable mientras editas)."""
        if aspect is not None and abs(aspect - self._view_aspect) > 1e-4:
            self.set_aspect(self._image_aspect, aspect)
        if self._view_box is not None:
            return self._view_box
        return (0.0, 0.0, 1.0, 1.0)

    def nearest(
        self,
        x: float,
        y: float,
        pick_radius: float = _PICK_RADIUS,
        *,
        scale_xy: tuple[float, float] = (1.0, 1.0),
    ) -> str | None:
        pool = self.active_points()
        sx, sy = scale_xy

        def _dist(name: str) -> float:
            dx, dy = self._offset(name, x, y)
            return math.hypot(dx * sx, dy * sy)

        # Preferir puntos visibles sobre ocultos solo si prácticamente coinciden (< 4 px).
        name = min(pool, key=lambda n: (_dist(n) + (3.5 if (sx > 50.0 and n in self.hidden) else 0.0)))
        return name if _dist(name) <= pick_radius else None

    def update(
        self,
        x: float,
        y: float,
        *,
        left: bool,
        right: bool,
        pick_radius: float = _PICK_RADIUS,
        scale_xy: tuple[float, float] = (1.0, 1.0),
        keep_offset: bool = False,
        pan_mode: bool = False,
    ) -> None:
        """Procesa el ratón en coords [0..1] de imagen: izq arrastra, der oculta/recupera."""
        if pan_mode:
            self._grabbed = None
            return

        if not left:
            self._grabbed = None
            self._grab_offset = (0.0, 0.0)
        elif self._grabbed is None:
            hit = self.nearest(x, y, pick_radius=pick_radius, scale_xy=scale_xy)
            self._grabbed = hit
            if hit is not None and keep_offset:
                px, py = self.position[hit]
                self._grab_offset = (px - x, py - y)
            else:
                self._grab_offset = (0.0, 0.0)

        if left and self._grabbed is not None:
            ox, oy = self._grab_offset
            self.position[self._grabbed] = (_clamp01(x + ox), _clamp01(y + oy))
            self.hidden.discard(self._grabbed)
            if self._grabbed in HAND_POINT_MAP:
                self._explicit_hands.add(self._grabbed)
            if self._grabbed in FACE_POINT_MAP:
                self._explicit_face.add(self._grabbed)

        if right and not self._was_right:
            name = self.nearest(x, y, pick_radius=pick_radius, scale_xy=scale_xy)
            if name is not None:
                self.hidden ^= {name}
                if name in HAND_POINT_MAP:
                    self._explicit_hands.add(name)
                if name in FACE_POINT_MAP:
                    self._explicit_face.add(name)
        self._was_right = right

    def result(self) -> ManualPoints:
        out: ManualPoints = {
            n: None if n in self.hidden else self.position[n] for n in EDITABLE_POINTS
        }
        for n in HAND_EDITABLE_POINTS:
            if n not in self.hidden:
                out[n] = self.position[n]
        for n in FACE_EDITABLE_POINTS:
            if n in self._explicit_face:
                out[n] = None if n in self.hidden else self.position[n]
        return out

    def _offset(self, name: str, x: float, y: float) -> tuple[float, float]:
        px, py = self.position[name]
        return px - x, py - y


def _point_style(name: str, hidden: bool, mode: str) -> tuple[tuple[int, int, int], int]:
    zoom = mode != "body"
    if hidden:
        return (165, 165, 175), 5 if zoom else 6
    if mode in ("left_hand", "right_hand") and name in HAND_POINT_MAP:
        role = HAND_POINT_MAP[name][2]
        if role == "base":
            return (245, 200, 50), 5
        if role == "mid":
            return (255, 145, 45), 5
    if name == "boca":
        return (235, 85, 195), 6
    color = (40, 150, 255) if "izq" in name else (255, 75, 65)
    return color, 6 if zoom else 5


def _composite_full(image_rgba: np.ndarray) -> np.ndarray:
    """Compone la imagen original a resolución completa sobre fondo neutro oscuro."""
    alpha = image_rgba[:, :, 3:4].astype(np.float32) / 255.0
    flat = image_rgba[:, :, :3].astype(np.float32) * alpha + _BACKDROP * (1.0 - alpha)
    return np.clip(flat, 0.0, 255.0).astype(np.uint8)


def _initial_window_size(full_w: int, full_h: int) -> tuple[int, int]:
    longest = max(full_w, full_h)
    scale = min(1.0, _MAX_VIEW / longest) if longest >= _MIN_VIEW else _MIN_VIEW / longest
    return max(320, round(full_w * scale)), max(240, round(full_h * scale))


def _fit_content_rect(
    crop_w: int, crop_h: int, win_w: int, win_h: int
) -> tuple[int, int, int, int]:
    """Rectángulo `(rx, ry, rw, rh)` centrado en la ventana manteniendo aspecto 1:1 del recorte."""
    scale = min(win_w / max(1, crop_w), win_h / max(1, crop_h))
    rw = max(16, int(round(crop_w * scale)))
    rh = max(16, int(round(crop_h * scale)))
    rx = max(0, (win_w - rw) // 2)
    ry = max(0, (win_h - rh) // 2)
    return rx, ry, min(win_w - rx, rw), min(win_h - ry, rh)


def _draw_outlined_text(
    canvas: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    for ink, width in (((0, 0, 0), 3), (color, 1)):
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, width, cv2.LINE_AA)


def _render_view(
    full_rgb: np.ndarray,
    model: PointsModel,
    view_box: ViewBox,
    win_size: tuple[int, int],
    *,
    hover_name: str | None = None,
    pan_mode: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Recorta desde alta resolución, preserva aspecto 1:1 y dibuja retícula/guías precisas."""
    full_h, full_w = full_rgb.shape[:2]
    win_w, win_h = max(64, int(win_size[0])), max(64, int(win_size[1]))
    vx, vy, vw, vh = view_box

    x0 = max(0, min(full_w - 2, int(round(vx * full_w))))
    y0 = max(0, min(full_h - 2, int(round(vy * full_h))))
    x1 = max(x0 + 2, min(full_w, int(round((vx + vw) * full_w))))
    y1 = max(y0 + 2, min(full_h, int(round((vy + vh) * full_h))))
    crop_w, crop_h = x1 - x0, y1 - y0
    rect = _fit_content_rect(crop_w, crop_h, win_w, win_h)
    rx, ry, rw, rh = rect

    interp = cv2.INTER_CUBIC if (rw > crop_w or rh > crop_h) else cv2.INTER_AREA
    patch = cv2.resize(full_rgb[y0:y1, x0:x1], (rw, rh), interpolation=interp)
    if rw == win_w and rh == win_h:
        canvas = patch
    else:
        canvas = np.full((win_h, win_w, 3), int(_BACKDROP), dtype=np.uint8)
        canvas[ry : ry + rh, rx : rx + rw] = patch

    hand_mode = model.mode in ("left_hand", "right_hand")

    def pixel(name: str) -> tuple[int, int]:
        px, py = model.position[name]
        return (
            rx + int(round(((px - vx) / max(1e-6, vw)) * (rw - 1))),
            ry + int(round(((py - vy) / max(1e-6, vh)) * (rh - 1))),
        )

    active = model.active_points()
    if model.mode == "body":
        edges = _BONES
    elif hand_mode:
        edges = _hand_edges("izq" if model.mode == "left_hand" else "der")
    else:
        edges = (("nariz", "boca"), ("boca", "menton"))

    for a, b in edges:
        pa, pb = pixel(a), pixel(b)
        if a not in model.hidden and b not in model.hidden:
            is_arch = hand_mode and a.startswith("base ") and b.startswith("base ")
            line_col = (220, 185, 60) if is_arch else (60, 220, 90)
            cv2.line(canvas, pa, pb, line_col, 1 if is_arch else 2, cv2.LINE_AA)
        else:
            cv2.line(canvas, pa, pb, (105, 110, 120), 1, cv2.LINE_AA)

    for name in active:
        hidden = name in model.hidden
        is_grabbed = name == model._grabbed
        is_hover = name == hover_name and not is_grabbed
        color, rad = _point_style(name, hidden, model.mode)
        px, py = pixel(name)

        if is_grabbed:
            # Retícula abierta para ver exactamente el píxel debajo al colocar el punto.
            cv2.circle(canvas, (px, py), rad + 5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), rad + 5, (80, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (px - 10, py), (px - 3, py), (80, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (px + 3, py), (px + 10, py), (80, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (px, py - 10), (px, py - 3), (80, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (px, py + 3), (px, py + 10), (80, 255, 255), 1, cv2.LINE_AA)
        else:
            if is_hover:
                cv2.circle(canvas, (px, py), rad + 5, (255, 240, 90), 2, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), rad + 2, (255, 255, 255), 1 if hidden else -1, cv2.LINE_AA)
            if not hidden:
                cv2.circle(canvas, (px, py), rad, color, -1, cv2.LINE_AA)

        if hand_mode:
            stem = name.replace(" izq", "").replace(" der", "")
            label = _SHORT_HAND_LABELS.get(stem, stem)
            fscale = 0.40
        else:
            label = (
                f"{name} (ausente)"
                if (model.mode == "face" and hidden and name in FACE_POINT_MAP)
                else name
            )
            fscale = 0.43
        txt_col = (255, 240, 120) if (is_hover or is_grabbed) else (255, 255, 255)
        _draw_outlined_text(canvas, label, (px + 9, py - 6), fscale, txt_col)

    zoom_pct = int(round(100.0 / max(1e-3, min(vw, vh))))
    banner = (
        f"Modo: {_MODE_LABELS[model.mode]} ({zoom_pct}%)  |  "
        "[M] modo · Rueda/+/- zoom · Espacio/Flechas mover · [R] centrar · [G] reagrupar · [Enter] guardar"
    )
    _draw_outlined_text(canvas, banner, (10, 22), 0.44)
    if model._grabbed is not None:
        sub = f"Moviendo: {model._grabbed} (suelta clic para fijar)"
        _draw_outlined_text(canvas, sub, (10, 44), 0.45, (110, 255, 255))
    elif pan_mode:
        _draw_outlined_text(canvas, "Paneo activo (arrastra para mover vista)", (10, 44), 0.45, (255, 230, 120))
    elif hover_name is not None:
        tag = "oculto · clic=activar y mover" if hover_name in model.hidden else "clic izq=mover · clic der=ocultar"
        _draw_outlined_text(canvas, f"Punto: {hover_name} ({tag})", (10, 44), 0.45, (255, 240, 120))
    return canvas, rect


def edit_points(image_rgba: np.ndarray, points: ManualPoints) -> ManualPoints | None:
    """Abre la ventana de edición precisa; devuelve los puntos corregidos o None si se cancela."""
    full_rgb = _composite_full(image_rgba)
    full_h, full_w = full_rgb.shape[:2]
    full_aspect = float(full_w) / float(max(1, full_h))
    win_init = _initial_window_size(full_w, full_h)
    model = PointsModel(points, image_aspect=full_aspect)

    title = "Curituber Editor · Arrastra puntos | Rueda: zoom | Espacio/Centro: mover vista | Enter: guardar"
    with GlfwWindow(*win_init, title=title, vsync=True, app_id="curituber") as window:
        quad = TexturedQuadRenderer(window.ctx, *win_init)
        saved = False
        prev_pan_cursor: tuple[float, float] | None = None
        last_rect = (0, 0, win_init[0], win_init[1])

        while not saved and not window.should_close():
            fb_w, fb_h = window.framebuffer_size()
            model.set_aspect(full_aspect, float(fb_w) / float(max(1, fb_h)))

            if window.key_just_pressed(glfw.KEY_M) or window.key_just_pressed(glfw.KEY_TAB):
                model.cycle_mode()
            if window.key_just_pressed(glfw.KEY_R):
                model.reset_view()
            if window.key_just_pressed(glfw.KEY_G):
                model.regroup_active_points()

            vx, vy, vw, vh = model.viewport()
            rx, ry, rw, rh = last_rect
            cx, cy = window.cursor_fraction()
            cur_px_x, cur_px_y = cx * fb_w, cy * fb_h
            img_x = float(np.clip(vx + ((cur_px_x - rx) / max(1, rw)) * vw, 0.0, 1.0))
            img_y = float(np.clip(vy + ((cur_px_y - ry) / max(1, rh)) * vh, 0.0, 1.0))

            # Zoom con rueda o teclas +/-
            scroll = window.consume_scroll()
            if window.key_just_pressed(glfw.KEY_EQUAL) or window.key_just_pressed(glfw.KEY_KP_ADD):
                scroll += 1.0
            if window.key_just_pressed(glfw.KEY_MINUS) or window.key_just_pressed(glfw.KEY_KP_SUBTRACT):
                scroll -= 1.0
            if abs(scroll) > 1e-3:
                model.zoom_at(img_x, img_y, 0.82 ** scroll)
                vx, vy, vw, vh = model.viewport()

            # Paneo manual con botón central, Espacio+clic o flechas (sin interferir con puntos).
            pan_step_x = vw * 0.025
            pan_step_y = vh * 0.025
            if window.key_down(glfw.KEY_LEFT):
                model.pan(-pan_step_x, 0.0)
            if window.key_down(glfw.KEY_RIGHT):
                model.pan(pan_step_x, 0.0)
            if window.key_down(glfw.KEY_UP):
                model.pan(0.0, -pan_step_y)
            if window.key_down(glfw.KEY_DOWN):
                model.pan(0.0, pan_step_y)

            left_down = window.mouse_down(glfw.MOUSE_BUTTON_LEFT)
            right_down = window.mouse_down(glfw.MOUSE_BUTTON_RIGHT)
            mid_down = window.mouse_down(glfw.MOUSE_BUTTON_MIDDLE)
            space_pan = window.key_down(glfw.KEY_SPACE) and left_down
            panning = mid_down or space_pan
            if panning:
                if prev_pan_cursor is not None:
                    dx = (prev_pan_cursor[0] - cur_px_x) / max(1, rw) * vw
                    dy = (prev_pan_cursor[1] - cur_px_y) / max(1, rh) * vh
                    model.pan(dx, dy)
                prev_pan_cursor = (cur_px_x, cur_px_y)
            else:
                prev_pan_cursor = None

            vx, vy, vw, vh = model.viewport()
            img_x = float(np.clip(vx + ((cur_px_x - rx) / max(1, rw)) * vw, 0.0, 1.0))
            img_y = float(np.clip(vy + ((cur_px_y - ry) / max(1, rh)) * vh, 0.0, 1.0))
            scale_xy = (rw / max(1e-6, vw), rh / max(1e-6, vh))
            pick_px = _SCREEN_ZOOM_PICK_PX if model.mode != "body" else _SCREEN_PICK_PX

            model.update(
                img_x,
                img_y,
                left=left_down,
                right=right_down,
                pick_radius=pick_px,
                scale_xy=scale_xy,
                keep_offset=True,
                pan_mode=panning or window.key_down(glfw.KEY_SPACE),
            )
            hover = None if (left_down or panning) else model.nearest(
                img_x, img_y, pick_radius=pick_px, scale_xy=scale_xy
            )

            canvas, last_rect = _render_view(
                full_rgb,
                model,
                (vx, vy, vw, vh),
                (fb_w, fb_h),
                hover_name=hover,
                pan_mode=panning or window.key_down(glfw.KEY_SPACE),
            )
            window.begin_frame()
            quad.draw_rgb(canvas)
            window.end_frame()
            saved = window.key_just_pressed(glfw.KEY_ENTER) or window.key_just_pressed(
                glfw.KEY_KP_ENTER
            )
        quad.release()
    return model.result() if saved else None
