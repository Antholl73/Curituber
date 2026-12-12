"""Editor visual de puntos del cuerpo y zoom de manos para corregir la pose de una imagen."""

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

_MIN_VIEW, _MAX_VIEW = 480, 900  # Lado mayor de la ventana, en píxeles
_BACKDROP = 110.0
_PICK_RADIUS = 0.04  # Distancia máxima al cursor para agarrar un punto (fracción de vista)
_HAND_PICK_RADIUS = 0.026
_MODES = ("body", "left_hand", "right_hand", "face")
_MODE_LABELS = {
    "body": "Cuerpo",
    "left_hand": "Mano izq (11 pts)",
    "right_hand": "Mano der (11 pts)",
    "face": "Cara (boca · clic der=sin boca)",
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
# Figura de partida para puntos que no se detectaron (fracciones de la imagen).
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


def _hand_basis(
    elbow: tuple[float, float], wrist: tuple[float, float], side: str
) -> tuple[float, float, float, float, float]:
    """Devuelve `(flen, ux, uy, px, py)` en coords de imagen (+px/+py hacia pulgar)."""
    dx, dy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    flen = max(0.03, math.hypot(dx, dy))
    ux, uy = dx / flen, dy / flen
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
    """Coloca un punto orientativo de dedo (si ya hay punta guardada, ancla base/medio a ella)."""
    flen, ux, uy, px, py = _hand_basis(elbow, wrist, side)
    if tip is not None and role != "tip":
        rx, ry = tip[0] - wrist[0], tip[1] - wrist[1]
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
        return float(np.clip(fx, 0.0, 1.0)), float(np.clip(fy, 0.0, 1.0))

    al_f, ac_f = _HAND_TEMPLATE[(fname, role)]
    fx = wrist[0] + flen * (al_f * ux + ac_f * px)
    fy = wrist[1] + flen * (al_f * uy + ac_f * py)
    return float(np.clip(fx, 0.0, 1.0)), float(np.clip(fy, 0.0, 1.0))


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


class PointsModel:
    """Estado del editor, sin ventana: modo cuerpo/manos, arrastre y ocultado de puntos."""

    def __init__(self, points: ManualPoints) -> None:
        self.mode: str = "body"
        self.position = {n: points.get(n) or _DEFAULT_FIGURE[n] for n in EDITABLE_POINTS}
        self.hidden = {n for n in EDITABLE_POINTS if points.get(n) is None}
        # Si "menton" falta (puntos guardados antiguos), colocarlo entre nariz y hombros en la figura frontal.
        if "menton" in self.hidden and points.get("nariz") is not None:
            nx, ny = self.position["nariz"]
            shs = [self.position[k] for k in ("hombro izq", "hombro der") if k not in self.hidden]
            sh_y = sum(p[1] for p in shs) / len(shs) if shs else min(1.0, ny + 0.08)
            self.position["menton"] = (nx, ny + 0.65 * max(0.02, sh_y - ny))

        tip_key = {
            (side, fname): key
            for key, (side, fname, role) in HAND_POINT_MAP.items()
            if role == "tip"
        }
        for name, (side, fname, role) in HAND_POINT_MAP.items():
            raw = points.get(name)
            if raw is not None:
                self.position[name] = raw
            else:
                el = self.position["codo izq" if side == "left" else "codo der"]
                wr = self.position["muneca izq" if side == "left" else "muneca der"]
                saved_tip = points.get(tip_key[(side, fname)])
                self.position[name] = _default_hand_point(el, wr, side, fname, role, tip=saved_tip)
                self.hidden.add(name)

        self._explicit_face: set[str] = {n for n in FACE_EDITABLE_POINTS if n in points}
        nx, ny = self.position["nariz"]
        _, cy = self.position["menton"]
        face_h = max(0.025, cy - ny)
        face_defaults = {
            "boca": (nx, float(np.clip(ny + 0.44 * face_h, 0.0, 1.0))),
        }
        for name in FACE_EDITABLE_POINTS:
            raw = points.get(name)
            if raw is not None:
                self.position[name] = raw
            else:
                self.position[name] = face_defaults[name]
                self.hidden.add(name)

        self._grabbed: str | None = None
        self._was_right = False

    def cycle_mode(self) -> str:
        """Alterna entre cuerpo completo, zoom de manos y zoom de cara (ojos/boca)."""
        self._grabbed = None
        self.mode = _MODES[(_MODES.index(self.mode) + 1) % len(_MODES)]
        return self.mode

    def active_points(self) -> tuple[str, ...]:
        if self.mode == "left_hand":
            return ("muneca izq", *(k for k, (s, _, _) in HAND_POINT_MAP.items() if s == "left"))
        if self.mode == "right_hand":
            return ("muneca der", *(k for k, (s, _, _) in HAND_POINT_MAP.items() if s == "right"))
        if self.mode == "face":
            return ("nariz", "menton", *FACE_EDITABLE_POINTS)
        return tuple(EDITABLE_POINTS)

    def viewport(self, aspect: float = 1.0) -> tuple[float, float, float, float]:
        """Caja `(x0, y0, w, h)` en [0..1] de la imagen visible según el modo actual."""
        if self.mode == "body":
            return (0.0, 0.0, 1.0, 1.0)
        if self.mode == "face":
            nx, ny = self.position["nariz"]
            _, cy = self.position["menton"]
            face_h = max(0.035, cy - ny)
            half_y = float(np.clip(2.2 * face_h, 0.08, 0.28))
            half_x = half_y / max(0.25, aspect)
            vw, vh = min(1.0, 2.0 * half_x), min(1.0, 2.0 * half_y)
            x0 = float(np.clip(nx - 0.5 * vw, 0.0, 1.0 - vw))
            y0 = float(np.clip((ny + 0.1 * face_h) - 0.5 * vh, 0.0, 1.0 - vh))
            return (x0, y0, vw, vh)
        side = "left" if self.mode == "left_hand" else "right"
        el = self.position["codo izq" if side == "left" else "codo der"]
        wr = self.position["muneca izq" if side == "left" else "muneca der"]
        visible_pts = [self.position[n] for n in self.active_points() if n not in self.hidden]
        if len(visible_pts) >= 3:
            xs = [p[0] for p in visible_pts]
            ys = [p[1] for p in visible_pts]
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            span = max((max(xs) - min(xs)) * aspect, max(ys) - min(ys))
            half_y = float(np.clip(0.85 * span, 0.08, 0.28))
        else:
            cx, cy = wr[0] + 0.35 * (wr[0] - el[0]), wr[1] + 0.35 * (wr[1] - el[1])
            half_y = float(
                np.clip(1.45 * math.hypot((wr[0] - el[0]) * aspect, wr[1] - el[1]), 0.08, 0.28)
            )
        half_x = half_y / max(0.25, aspect)
        vw, vh = min(1.0, 2.0 * half_x), min(1.0, 2.0 * half_y)
        x0 = float(np.clip(cx - 0.5 * vw, 0.0, 1.0 - vw))
        y0 = float(np.clip(cy - 0.5 * vh, 0.0, 1.0 - vh))
        return (x0, y0, vw, vh)

    def nearest(self, x: float, y: float, pick_radius: float = _PICK_RADIUS) -> str | None:
        pool = self.active_points()
        name = min(pool, key=lambda n: math.hypot(*self._offset(n, x, y)))
        return name if math.hypot(*self._offset(name, x, y)) <= pick_radius else None

    def update(
        self, x: float, y: float, *, left: bool, right: bool, pick_radius: float = _PICK_RADIUS
    ) -> None:
        """Procesa el ratón en coordenadas [0..1] de imagen: izq arrastra, der oculta/recupera."""
        if not left:
            self._grabbed = None
        elif self._grabbed is None:
            self._grabbed = self.nearest(x, y, pick_radius=pick_radius)
        if left and self._grabbed is not None:
            self.position[self._grabbed] = (min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))
            self.hidden.discard(self._grabbed)
            if self._grabbed in FACE_POINT_MAP:
                self._explicit_face.add(self._grabbed)
        if right and not self._was_right:
            name = self.nearest(x, y, pick_radius=pick_radius)
            if name is not None:
                self.hidden ^= {name}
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
        return (150, 150, 150), 5 if zoom else 6
    if mode in ("left_hand", "right_hand") and name in HAND_POINT_MAP:
        role = HAND_POINT_MAP[name][2]
        if role == "base":
            return (245, 200, 50), 5
        if role == "mid":
            return (255, 145, 45), 5
    if name == "boca":
        return (235, 85, 195), 6
    color = (40, 140, 255) if "izq" in name else (255, 70, 60)
    return color, 6 if zoom else 5


def _render_view(
    base: np.ndarray, model: PointsModel, view_box: tuple[float, float, float, float]
) -> np.ndarray:
    """Recorta `base` a `view_box`, reescala a la ventana y dibuja los puntos activos."""
    h, w = base.shape[:2]
    vx, vy, vw, vh = view_box
    x0, y0 = int(round(vx * w)), int(round(vy * h))
    x1, y1 = max(x0 + 2, int(round((vx + vw) * w))), max(y0 + 2, int(round((vy + vh) * h)))
    hand_mode = model.mode in ("left_hand", "right_hand")
    canvas = (
        cv2.resize(base[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_CUBIC)
        if model.mode != "body"
        else base.copy()
    )

    def pixel(name: str) -> tuple[int, int]:
        px, py = model.position[name]
        return (
            int(round(((px - vx) / max(1e-6, vw)) * (w - 1))),
            int(round(((py - vy) / max(1e-6, vh)) * (h - 1))),
        )

    active = model.active_points()
    if model.mode == "body":
        edges = _BONES
    elif hand_mode:
        edges = _hand_edges("izq" if model.mode == "left_hand" else "der")
    else:
        edges = (("nariz", "boca"), ("boca", "menton"))

    for a, b in edges:
        if a not in model.hidden and b not in model.hidden:
            is_arch = hand_mode and a.startswith("base ") and b.startswith("base ")
            line_col = (220, 185, 60) if is_arch else (60, 220, 90)
            cv2.line(canvas, pixel(a), pixel(b), line_col, 1 if is_arch else 2, cv2.LINE_AA)
    for name in active:
        hidden = name in model.hidden
        color, rad = _point_style(name, hidden, model.mode)
        cv2.circle(canvas, pixel(name), rad + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, pixel(name), rad, color, 1 if hidden else -1, cv2.LINE_AA)
        px, py = pixel(name)
        if hand_mode:
            stem = name.replace(" izq", "").replace(" der", "")
            label = _SHORT_HAND_LABELS.get(stem, stem)
            fscale = 0.38
        else:
            label = f"{name} (ausente)" if (model.mode == "face" and hidden and name in FACE_POINT_MAP) else name
            fscale = 0.42
        for ink, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(
                canvas, label, (px + 8, py - 5), cv2.FONT_HERSHEY_SIMPLEX, fscale, ink, width, cv2.LINE_AA
            )

    banner = f"Modo: {_MODE_LABELS[model.mode]}  |  [M] cuerpo/manos/cara  |  [Enter] guardar"
    for ink, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(canvas, banner, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, ink, width, cv2.LINE_AA)
    return canvas


def _preview(image_rgba: np.ndarray) -> np.ndarray:
    """Imagen RGB a tamaño de ventana, con gris donde la original es transparente."""
    h, w = image_rgba.shape[:2]
    longest = max(h, w)
    scale = min(1.0, _MAX_VIEW / longest) if longest >= _MIN_VIEW else _MIN_VIEW / longest
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    alpha = image_rgba[:, :, 3:].astype(np.float32) / 255.0
    flat = image_rgba[:, :, :3] * alpha + _BACKDROP * (1.0 - alpha)
    return cv2.resize(flat.astype(np.uint8), size, interpolation=cv2.INTER_AREA)


def edit_points(image_rgba: np.ndarray, points: ManualPoints) -> ManualPoints | None:
    """Abre la ventana de edición; devuelve los puntos corregidos o None si se cancela."""
    base = _preview(image_rgba)
    size = (base.shape[1], base.shape[0])
    aspect = float(size[0]) / float(max(1, size[1]))
    model = PointsModel(points)

    title = "Curituber - arrastra puntos | M: zoom manos | clic der: ocultar | Enter: guardar | Esc: cancelar"
    with GlfwWindow(*size, title=title, vsync=True) as window:
        quad = TexturedQuadRenderer(window.ctx, *size)
        saved = False
        while not saved and not window.should_close():
            if window.key_just_pressed(glfw.KEY_M) or window.key_just_pressed(glfw.KEY_TAB):
                model.cycle_mode()
            vx, vy, vw, vh = model.viewport(aspect)
            cx, cy = window.cursor_fraction()
            base_pick = _HAND_PICK_RADIUS if model.mode != "body" else _PICK_RADIUS
            model.update(
                vx + cx * vw,
                vy + cy * vh,
                left=window.mouse_down(glfw.MOUSE_BUTTON_LEFT),
                right=window.mouse_down(glfw.MOUSE_BUTTON_RIGHT),
                pick_radius=base_pick * max(vw, vh),
            )
            canvas = _render_view(base, model, (vx, vy, vw, vh))
            window.begin_frame()
            quad.draw_rgb(canvas)
            window.end_frame()
            saved = window.key_just_pressed(glfw.KEY_ENTER) or window.key_just_pressed(
                glfw.KEY_KP_ENTER
            )
        quad.release()
    return model.result() if saved else None
