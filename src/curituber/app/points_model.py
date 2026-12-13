"""Estado del editor de puntos: posiciones, puntos ocultos, modo (cuerpo/manos/cara) y zoom.

No dibuja ni abre ventanas (eso es `points_editor.py`), así que se prueba sin pantalla.
Todas las coordenadas van en fracciones `[0, 1]` de la imagen original: `(x, y)` con el
origen arriba a la izquierda. La "caja de vista" `(x0, y0, ancho, alto)` es la zona visible.
"""

from __future__ import annotations

import math

import numpy as np

from curituber.app.points_guides import clamp01, default_hand_point, estimate_missing_body_positions
from curituber.avatar.pose_points import (
    EDITABLE_POINTS,
    FACE_EDITABLE_POINTS,
    FACE_POINT_MAP,
    HAND_EDITABLE_POINTS,
    HAND_POINT_MAP,
    ManualPoints,
)

PICK_RADIUS = 0.04  # Radio de agarre por defecto en [0, 1] (pruebas sin pantalla)
_MIN_ZOOM_VH = 0.05  # Zoom máximo: la vista nunca muestra menos del 5 % del alto
MODES = ("body", "left_hand", "right_hand", "face")
# Caja visible `(x0, y0, ancho, alto)` en fracciones de la imagen.
ViewBox = tuple[float, float, float, float]

# Tablas fijas por mano (se calculan una vez; se consultan en cada frame del editor).
_ARM_KEYS = {"left": ("codo izq", "muneca izq"), "right": ("codo der", "muneca der")}
_HAND_KEYS = {
    side: tuple(k for k, (s, _, _) in HAND_POINT_MAP.items() if s == side)
    for side in ("left", "right")
}
_TIP_KEY = {(s, f): k for k, (s, f, role) in HAND_POINT_MAP.items() if role == "tip"}
_MODE_SIDE = {"left_hand": "left", "right_hand": "right"}
# Puntos que se ven y se pueden agarrar en cada modo.
_ACTIVE_BY_MODE: dict[str, tuple[str, ...]] = {
    "body": tuple(EDITABLE_POINTS),
    "left_hand": ("muneca izq", *_HAND_KEYS["left"]),
    "right_hand": ("muneca der", *_HAND_KEYS["right"]),
    "face": ("nariz", "menton", *FACE_EDITABLE_POINTS),
}


class PointsModel:
    """Estado estable del editor: cámara bloqueada en zoom, paneo manual y arrastre sin saltos.

    - `position`: todos los puntos (también los ocultos, para poder recuperarlos en su sitio).
    - `hidden`: puntos que no se ven en la imagen; se guardan como `None`.
    - `_explicit_*`: puntos de manos/cara que la persona ya tocó (no se recolocan solos).
    """

    def __init__(self, points: ManualPoints, *, image_aspect: float = 1.0) -> None:
        self.mode: str = "body"
        self._image_aspect = max(0.2, float(image_aspect))
        self._view_aspect = self._image_aspect
        self.position = estimate_missing_body_positions(points)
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
        """Coloca los puntos de dedos: los de `points` tal cual y el resto junto a la muñeca.

        Con `only_hidden` solo se recolocan los ocultos que la persona aún no ha tocado.
        """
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
            elbow_key, wrist_key = _ARM_KEYS[side]
            # Si se conoce la punta del dedo, la base y el nudillo se alinean con ella.
            tip_name = _TIP_KEY[(side, fname)]
            if points is not None:
                saved_tip = src.get(tip_name)
            elif tip_name in self.hidden:
                saved_tip = None
            else:
                saved_tip = self.position.get(tip_name)
            self.position[name] = default_hand_point(
                self.position[elbow_key], self.position[wrist_key], side, fname, role, tip=saved_tip
            )
            self.hidden.add(name)

    def _place_face_guides(self, *, only_hidden: bool = True) -> None:
        """Pone la boca a ~44 % del tramo nariz -> mentón si falta (o siempre, sin `only_hidden`).

        Una boca marcada como ausente (`None`) también necesita sitio: se dibuja como aro gris
        "boca (ausente)" en el modo Cara y se puede reactivar con un clic.
        """
        placed = "boca" in self.position
        keep = "boca" not in self.hidden or "boca" in self._explicit_face
        if only_hidden and placed and keep:
            return
        nx, ny = self.position["nariz"]
        _, cy = self.position["menton"]
        face_h = max(0.025, cy - ny)
        self.position["boca"] = (nx, clamp01(ny + 0.44 * face_h))

    @property
    def grabbed(self) -> str | None:
        """Nombre del punto que se está arrastrando ahora mismo (None si ninguno)."""
        return self._grabbed

    def _aspect_ratio(self, aspect: float | None = None) -> float:
        """Cuánto más ancha es la ventana que la imagen (para que el zoom no deforme)."""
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
        """Encuadre automático del modo: None (imagen entera) en cuerpo, zoom en manos y cara."""
        if self.mode == "body":
            return None
        if self.mode == "face":
            nx, ny = self.position["nariz"]
            _, cy = self.position["menton"]
            face_h = max(0.035, cy - ny)
            half_y = float(np.clip(2.0 * face_h, 0.08, 0.24))
            return self._fit_box(nx, ny + 0.12 * face_h, half_y, aspect)

        elbow_key, wrist_key = _ARM_KEYS[_MODE_SIDE[self.mode]]
        el, wr = self.position[elbow_key], self.position[wrist_key]
        # Ignorar puntos atípicos muy lejanos para que un punto perdido no rompa el zoom.
        near_pts = [
            pt
            for n in self.active_points()
            if n not in self.hidden
            and math.hypot((pt := self.position[n])[0] - wr[0], pt[1] - wr[1]) <= 0.24
        ]
        ratio = self._aspect_ratio(aspect)
        if len(near_pts) >= 3:
            xs = [p[0] for p in near_pts]
            ys = [p[1] for p in near_pts]
            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            span_y = max((max(xs) - min(xs)) / max(0.2, ratio), max(ys) - min(ys))
            half_y = float(np.clip(0.85 * span_y, 0.08, 0.24))
        else:
            # Sin puntos de mano útiles: centrar un poco más allá de la muñeca, siguiendo el brazo.
            dx, dy = wr[0] - el[0], wr[1] - el[1]
            forearm = math.hypot(dx, dy)
            step = float(np.clip(forearm, 0.05, 0.15))
            ux, uy = (dx / forearm, dy / forearm) if forearm > 1e-4 else (0.0, 1.0)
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
            center_x, center_y = vx + 0.5 * vw, vy + 0.5 * vh
            self._view_box = self._fit_box(center_x, center_y, 0.5 * vh, self._view_aspect)

    def cycle_mode(self) -> str:
        """Pasa al siguiente modo (cuerpo -> mano izq -> mano der -> cara) y fija su encuadre."""
        self._grabbed = None
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        if self.mode in _MODE_SIDE:
            self._place_hand_guides(side_filter=_MODE_SIDE[self.mode], only_hidden=True)
        elif self.mode == "face":
            self._place_face_guides(only_hidden=True)
        self._view_box = self._frame_mode_box()
        return self.mode

    def reset_view(self, aspect: float | None = None) -> None:
        """Re-centra el zoom del modo actual sin mover los puntos."""
        self._view_box = self._frame_mode_box(aspect)

    def regroup_active_points(self) -> None:
        """[G] Recoloca los puntos ocultos del modo actual en su sitio anatómico."""
        if self.mode in _MODE_SIDE:
            side = _MODE_SIDE[self.mode]
            elbow_key, wrist_key = _ARM_KEYS[side]
            el, wr = self.position[elbow_key], self.position[wrist_key]
            for name in _HAND_KEYS[side]:
                if name in self.hidden:
                    _, fname, role = HAND_POINT_MAP[name]
                    self.position[name] = default_hand_point(el, wr, side, fname, role)
            self._view_box = self._frame_mode_box()
        elif self.mode == "face":
            self._explicit_face.discard("boca")
            self.hidden.discard("boca")
            self._place_face_guides(only_hidden=False)
            self._view_box = self._frame_mode_box()
        else:
            # Cuerpo: se re-estiman solo los ocultos a partir de los que sí están colocados.
            missing_src: ManualPoints = {
                n: None if n in self.hidden else self.position[n] for n in EDITABLE_POINTS
            }
            rebuilt = estimate_missing_body_positions(missing_src)
            for n in EDITABLE_POINTS:
                if n in self.hidden:
                    self.position[n] = rebuilt[n]
            self._view_box = None

    def zoom_at(
        self, img_x: float, img_y: float, factor: float, aspect: float | None = None
    ) -> None:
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
        """Puntos visibles y editables en el modo actual."""
        return _ACTIVE_BY_MODE.get(self.mode, _ACTIVE_BY_MODE["body"])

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
        pick_radius: float = PICK_RADIUS,
        *,
        scale_xy: tuple[float, float] = (1.0, 1.0),
    ) -> str | None:
        """Punto activo más cercano a `(x, y)` dentro de `pick_radius`, o None.

        `scale_xy` pasa las distancias a píxeles de pantalla, para que el radio de agarre se
        sienta igual con cualquier zoom.
        """
        pool = self.active_points()
        sx, sy = scale_xy

        def _dist(name: str) -> float:
            dx, dy = self._offset(name, x, y)
            return math.hypot(dx * sx, dy * sy)

        # Preferir puntos visibles sobre ocultos solo si prácticamente coinciden (< 4 px).
        hidden_penalty = 3.5 if sx > 50.0 else 0.0
        name = min(pool, key=lambda n: _dist(n) + (hidden_penalty if n in self.hidden else 0.0))
        return name if _dist(name) <= pick_radius else None

    def update(
        self,
        x: float,
        y: float,
        *,
        left: bool,
        right: bool,
        pick_radius: float = PICK_RADIUS,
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
            self.position[self._grabbed] = (clamp01(x + ox), clamp01(y + oy))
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
        """Puntos a guardar: cuerpo siempre (None = oculto), dedos solo los visibles y la boca
        solo si se tocó (None = "este personaje no tiene boca")."""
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
        """Vector desde el cursor `(x, y)` hasta el punto `name`."""
        px, py = self.position[name]
        return px - x, py - y
