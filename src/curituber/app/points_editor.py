"""Ventana del editor de puntos: dibuja la imagen con zoom 1:1 y traduce ratón/teclado.

El estado (qué punto se mueve, qué está oculto, dónde está el zoom) vive en `PointsModel`;
aquí solo se recorta la imagen visible, se pintan huesos/puntos/etiquetas y se lee la entrada.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import glfw
import numpy as np

from curituber.app.points_face import split_handle
from curituber.app.points_face_draw import draw_face_boxes
from curituber.app.points_model import PointsModel, ViewBox
from curituber.avatar.pose_points import FACE_POINT_MAP, HAND_POINT_MAP, ManualPoints
from curituber.render.video_quad import TexturedQuadRenderer
from curituber.render.window import GlfwWindow

_MIN_VIEW, _MAX_VIEW = 640, 1100  # Lado mayor inicial de la ventana, en píxeles
_BACKDROP = 44.0  # Fondo neutro oscuro para contrastar siluetas claras y oscuras
_SCREEN_PICK_PX = 22.0  # Radio de agarre en píxeles de pantalla (igual con cualquier zoom)
_SCREEN_ZOOM_PICK_PX = 26.0  # Algo mayor en los zooms de manos y cara
_MODE_LABELS = {
    "body": "Cuerpo",
    "left_hand": "Mano izq (11 pts)",
    "right_hand": "Mano der (11 pts)",
    "face": "Cara (ojos y boca · clic der=ausente)",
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


# Huesos que se dibujan en cada modo del editor.
_HAND_EDGES = {"left_hand": _hand_edges("izq"), "right_hand": _hand_edges("der")}
_MODE_EDGES: dict[str, tuple[tuple[str, str], ...]] = {
    "body": _BONES,
    **_HAND_EDGES,
    "face": (("ojo der", "ojo izq"), ("nariz", "boca"), ("boca", "menton")),
}


def _point_style(name: str, hidden: bool, mode: str) -> tuple[tuple[int, int, int], int]:
    """Color y radio de un punto según su estado (oculto, base o nudillo de dedo, boca)."""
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
    if name in ("ojo izq", "ojo der"):
        return (70, 215, 255), 6
    color = (40, 150, 255) if "izq" in name else (255, 75, 65)
    return color, 6 if zoom else 5


def _composite_full(image_rgba: np.ndarray) -> np.ndarray:
    """Compone la imagen original a resolución completa sobre fondo neutro oscuro."""
    alpha = image_rgba[:, :, 3:4].astype(np.float32) / 255.0
    flat = image_rgba[:, :, :3].astype(np.float32) * alpha + _BACKDROP * (1.0 - alpha)
    return np.clip(flat, 0.0, 255.0).astype(np.uint8)


def _initial_window_size(full_w: int, full_h: int) -> tuple[int, int]:
    """Tamaño inicial de ventana: la imagen escalada a un lado de 640-1100 px."""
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
    """Texto blanco (o `color`) con borde negro: legible sobre cualquier fondo."""
    for ink, width in (((0, 0, 0), 3), (color, 1)):
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, width, cv2.LINE_AA)


def _crop_to_window(
    full_rgb: np.ndarray, view_box: ViewBox, win_w: int, win_h: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Recorta la zona visible a resolución completa y la encaja 1:1 (sin deformar) en la ventana.

    Devuelve el lienzo de la ventana y el rectángulo `(rx, ry, rw, rh)` que ocupa la imagen.
    """
    full_h, full_w = full_rgb.shape[:2]
    vx, vy, vw, vh = view_box
    x0 = max(0, min(full_w - 2, int(round(vx * full_w))))
    y0 = max(0, min(full_h - 2, int(round(vy * full_h))))
    x1 = max(x0 + 2, min(full_w, int(round((vx + vw) * full_w))))
    y1 = max(y0 + 2, min(full_h, int(round((vy + vh) * full_h))))
    crop_w, crop_h = x1 - x0, y1 - y0
    rect = _fit_content_rect(crop_w, crop_h, win_w, win_h)
    rx, ry, rw, rh = rect

    # Al ampliar se interpola suave (cúbica); al reducir se promedia (INTER_AREA, sin aliasing).
    interp = cv2.INTER_CUBIC if (rw > crop_w or rh > crop_h) else cv2.INTER_AREA
    patch = cv2.resize(full_rgb[y0:y1, x0:x1], (rw, rh), interpolation=interp)
    if rw == win_w and rh == win_h:
        return patch, rect
    canvas = np.full((win_h, win_w, 3), int(_BACKDROP), dtype=np.uint8)
    canvas[ry : ry + rh, rx : rx + rw] = patch
    return canvas, rect


def _draw_edges(
    canvas: np.ndarray, model: PointsModel, pixel: Callable[[str], tuple[int, int]]
) -> None:
    """Huesos del modo actual: verdes si sus dos puntos se ven, grises si alguno está oculto."""
    hand_mode = model.mode in _HAND_EDGES
    for a, b in _MODE_EDGES[model.mode]:
        pa, pb = pixel(a), pixel(b)
        if a in model.hidden or b in model.hidden:
            cv2.line(canvas, pa, pb, (105, 110, 120), 1, cv2.LINE_AA)
            continue
        # El arco de nudillos (base -> base) se dibuja fino y dorado para ver el borde de la palma.
        is_arch = hand_mode and a.startswith("base ") and b.startswith("base ")
        line_col = (220, 185, 60) if is_arch else (60, 220, 90)
        cv2.line(canvas, pa, pb, line_col, 1 if is_arch else 2, cv2.LINE_AA)


def _draw_point(
    canvas: np.ndarray,
    model: PointsModel,
    name: str,
    center: tuple[int, int],
    hover_name: str | None,
) -> None:
    """Un punto con su etiqueta: retícula si se arrastra, aro amarillo si el cursor está encima."""
    px, py = center
    hidden = name in model.hidden
    is_grabbed = name == model.grabbed
    is_hover = name == hover_name and not is_grabbed
    color, rad = _point_style(name, hidden, model.mode)

    if is_grabbed:
        # Retícula abierta para ver exactamente el píxel debajo al colocar el punto.
        cyan = (80, 255, 255)
        cv2.circle(canvas, center, rad + 5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, center, rad + 5, cyan, 1, cv2.LINE_AA)
        cv2.line(canvas, (px - 10, py), (px - 3, py), cyan, 1, cv2.LINE_AA)
        cv2.line(canvas, (px + 3, py), (px + 10, py), cyan, 1, cv2.LINE_AA)
        cv2.line(canvas, (px, py - 10), (px, py - 3), cyan, 1, cv2.LINE_AA)
        cv2.line(canvas, (px, py + 3), (px, py + 10), cyan, 1, cv2.LINE_AA)
    else:
        if is_hover:
            cv2.circle(canvas, center, rad + 5, (255, 240, 90), 2, cv2.LINE_AA)
        # Oculto = solo el aro blanco; visible = disco blanco con el color del punto dentro.
        cv2.circle(canvas, center, rad + 2, (255, 255, 255), 1 if hidden else -1, cv2.LINE_AA)
        if not hidden:
            cv2.circle(canvas, center, rad, color, -1, cv2.LINE_AA)

    if model.mode in _HAND_EDGES:
        stem = name.replace(" izq", "").replace(" der", "")
        label, fscale = _SHORT_HAND_LABELS.get(stem, stem), 0.40
    else:
        absent = model.mode == "face" and hidden and name in FACE_POINT_MAP
        label, fscale = (f"{name} (ausente)" if absent else name), 0.43
    txt_col = (255, 240, 120) if (is_hover or is_grabbed) else (255, 255, 255)
    _draw_outlined_text(canvas, label, (px + 9, py - 6), fscale, txt_col)


def _draw_status(
    canvas: np.ndarray,
    model: PointsModel,
    view_box: ViewBox,
    hover_name: str | None,
    pan_mode: bool,
) -> None:
    """Cabecera con el modo, el zoom y los atajos, más una línea con lo que hace el ratón."""
    zoom_pct = int(round(100.0 / max(1e-3, min(view_box[2], view_box[3]))))
    banner = (
        f"Modo: {_MODE_LABELS[model.mode]} ({zoom_pct}%)  |  [M] modo · Rueda/+/- zoom · "
        "Espacio/Flechas mover · [R] centrar · [G] reagrupar · [Enter] guardar"
    )
    _draw_outlined_text(canvas, banner, (10, 22), 0.44)
    if model.grabbed is not None:
        handle = split_handle(model.grabbed)
        sub = (
            f"Tamaño de {handle[0]} (suelta clic para fijar)"
            if handle
            else f"Moviendo: {model.grabbed} (suelta clic para fijar)"
        )
        _draw_outlined_text(canvas, sub, (10, 44), 0.45, (110, 255, 255))
    elif pan_mode:
        sub = "Paneo activo (arrastra para mover vista)"
        _draw_outlined_text(canvas, sub, (10, 44), 0.45, (255, 230, 120))
    elif hover_name is not None and split_handle(hover_name):
        sub = f"Recuadro de {split_handle(hover_name)[0]} (arrastra el borde: ojo = de párpado a párpado)"
        _draw_outlined_text(canvas, sub, (10, 44), 0.45, (255, 240, 120))
    elif hover_name is not None:
        if hover_name in model.hidden:
            tag = "oculto · clic=activar y mover"
        else:
            tag = "clic izq=mover · clic der=ocultar"
        sub = f"Punto: {hover_name} ({tag})"
        _draw_outlined_text(canvas, sub, (10, 44), 0.45, (255, 240, 120))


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
    win_w, win_h = max(64, int(win_size[0])), max(64, int(win_size[1]))
    canvas, rect = _crop_to_window(full_rgb, view_box, win_w, win_h)
    rx, ry, rw, rh = rect
    vx, vy, vw, vh = view_box

    def to_px(point: tuple[float, float]) -> tuple[int, int]:
        """Coordenadas [0, 1] de la imagen -> píxel dentro del lienzo de la ventana."""
        return (
            rx + round(((point[0] - vx) / max(1e-6, vw)) * (rw - 1)),
            ry + round(((point[1] - vy) / max(1e-6, vh)) * (rh - 1)),
        )

    def pixel(name: str) -> tuple[int, int]:
        return to_px(model.position[name])

    _draw_edges(canvas, model, pixel)
    if model.mode == "face":
        draw_face_boxes(canvas, model, to_px, hover_name)
    for name in model.active_points():
        _draw_point(canvas, model, name, pixel(name), hover_name)
    _draw_status(canvas, model, view_box, hover_name, pan_mode)
    return canvas, rect


def _cursor_to_image(
    cursor_px: tuple[float, float], rect: tuple[int, int, int, int], view_box: ViewBox
) -> tuple[float, float]:
    """Cursor en píxeles de la ventana -> coordenadas `[0, 1]` de la imagen original."""
    rx, ry, rw, rh = rect
    vx, vy, vw, vh = view_box
    img_x = float(np.clip(vx + ((cursor_px[0] - rx) / max(1, rw)) * vw, 0.0, 1.0))
    img_y = float(np.clip(vy + ((cursor_px[1] - ry) / max(1, rh)) * vh, 0.0, 1.0))
    return img_x, img_y


def _zoom_steps(window: GlfwWindow) -> float:
    """Pasos de zoom de este frame: rueda del ratón y teclas +/- (positivo = acercar)."""
    steps = window.consume_scroll()
    if window.key_just_pressed(glfw.KEY_EQUAL) or window.key_just_pressed(glfw.KEY_KP_ADD):
        steps += 1.0
    if window.key_just_pressed(glfw.KEY_MINUS) or window.key_just_pressed(glfw.KEY_KP_SUBTRACT):
        steps -= 1.0
    return steps


def _pan_with_arrows(window: GlfwWindow, model: PointsModel, view_box: ViewBox) -> None:
    """Mueve la vista un 2.5 % de su tamaño por frame mientras se mantiene una flecha."""
    step_x, step_y = view_box[2] * 0.025, view_box[3] * 0.025
    for key, dx, dy in (
        (glfw.KEY_LEFT, -step_x, 0.0),
        (glfw.KEY_RIGHT, step_x, 0.0),
        (glfw.KEY_UP, 0.0, -step_y),
        (glfw.KEY_DOWN, 0.0, step_y),
    ):
        if window.key_down(key):
            model.pan(dx, dy)


def edit_points(image_rgba: np.ndarray, points: ManualPoints) -> ManualPoints | None:
    """Abre la ventana de edición precisa; devuelve los puntos corregidos o None si se cancela."""
    full_rgb = _composite_full(image_rgba)
    full_h, full_w = full_rgb.shape[:2]
    full_aspect = float(full_w) / float(max(1, full_h))
    win_init = _initial_window_size(full_w, full_h)
    model = PointsModel(points, image_aspect=full_aspect)

    title = (
        "Curituber Editor · Arrastra puntos | Rueda: zoom | "
        "Espacio/Centro: mover vista | Enter: guardar"
    )
    with GlfwWindow(*win_init, title=title, vsync=True, app_id="curituber") as window:
        quad = TexturedQuadRenderer(window.ctx, *win_init)
        saved = False
        prev_pan_cursor: tuple[float, float] | None = None
        last_rect = (0, 0, win_init[0], win_init[1])  # Dónde se dibujó la imagen el frame previo

        while not saved and not window.should_close():
            fb_w, fb_h = window.framebuffer_size()
            model.set_aspect(full_aspect, float(fb_w) / float(max(1, fb_h)))

            if window.key_just_pressed(glfw.KEY_M) or window.key_just_pressed(glfw.KEY_TAB):
                model.cycle_mode()
            if window.key_just_pressed(glfw.KEY_R):
                model.reset_view()
            if window.key_just_pressed(glfw.KEY_G):
                model.regroup_active_points()

            cx, cy = window.cursor_fraction()
            cursor_px = (cx * fb_w, cy * fb_h)

            # 1) Zoom centrado en el cursor (rueda o +/-).
            zoom = _zoom_steps(window)
            if abs(zoom) > 1e-3:
                img_x, img_y = _cursor_to_image(cursor_px, last_rect, model.viewport())
                model.zoom_at(img_x, img_y, 0.82**zoom)

            # 2) Paneo con flechas, botón central o Espacio + clic (sin mover ningún punto).
            _pan_with_arrows(window, model, model.viewport())
            left_down = window.mouse_down(glfw.MOUSE_BUTTON_LEFT)
            right_down = window.mouse_down(glfw.MOUSE_BUTTON_RIGHT)
            space_down = window.key_down(glfw.KEY_SPACE)
            panning = window.mouse_down(glfw.MOUSE_BUTTON_MIDDLE) or (space_down and left_down)
            if panning:
                if prev_pan_cursor is not None:
                    _, _, vw, vh = model.viewport()
                    _, _, rw, rh = last_rect
                    model.pan(
                        (prev_pan_cursor[0] - cursor_px[0]) / max(1, rw) * vw,
                        (prev_pan_cursor[1] - cursor_px[1]) / max(1, rh) * vh,
                    )
                prev_pan_cursor = cursor_px
            else:
                prev_pan_cursor = None

            # 3) Arrastrar / ocultar puntos con la vista ya definitiva de este frame.
            view_box = model.viewport()
            img_x, img_y = _cursor_to_image(cursor_px, last_rect, view_box)
            _, _, rw, rh = last_rect
            scale_xy = (rw / max(1e-6, view_box[2]), rh / max(1e-6, view_box[3]))
            pick_px = _SCREEN_ZOOM_PICK_PX if model.mode != "body" else _SCREEN_PICK_PX
            model.update(
                img_x,
                img_y,
                left=left_down,
                right=right_down,
                pick_radius=pick_px,
                scale_xy=scale_xy,
                keep_offset=True,
                pan_mode=panning or space_down,
            )
            hover = None
            if not (left_down or panning):
                hover = model.nearest(img_x, img_y, pick_radius=pick_px, scale_xy=scale_xy)

            canvas, last_rect = _render_view(
                full_rgb,
                model,
                view_box,
                (fb_w, fb_h),
                hover_name=hover,
                pan_mode=panning or space_down,
            )
            window.begin_frame()
            quad.draw_rgb(canvas)
            window.end_frame()
            saved = window.key_just_pressed(glfw.KEY_ENTER) or window.key_just_pressed(
                glfw.KEY_KP_ENTER
            )
        quad.release()
    return model.result() if saved else None
