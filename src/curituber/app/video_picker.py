"""Ventana interactiva GLFW para elegir personajes por plano con vista previa SAM 2.1 en vivo."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2
import glfw
import numpy as np

from curituber.app.video_picker_model import AvatarOption, PickedTarget, VideoPickerModel
from curituber.assets.models import SAM21_MODEL_KEYS, ensure_models
from curituber.render.video_quad import TexturedQuadRenderer
from curituber.render.window import GlfwWindow
from curituber.video.contracts import Shot, SwapMode, TargetSpec
from curituber.video.io import VideoFrameReader
from curituber.video.segmentation import FrameEmbedding, Sam21VideoSegmenter

_MIN_WIN_W, _MIN_WIN_H = 920, 560
_MAX_WIN_W, _MAX_WIN_H = 1180, 920
_TOP_HUD_H = 58
_BOT_HUD_H = 90
_BACKDROP = 26
_PALETTE_RGB: tuple[tuple[int, int, int], ...] = (
    (60, 225, 255),   # Cian (Personaje #1)
    (255, 155, 45),   # Naranja (Personaje #2)
    (235, 85, 225),   # Magenta (Personaje #3)
    (85, 235, 110),   # Verde lima (Personaje #4)
    (255, 230, 65),   # Amarillo (Personaje #5)
)


@dataclass(frozen=True)
class PickerUiLayout:
    """Zonas activas de ratón en la ventana del selector."""

    video_rect: tuple[int, int, int, int]
    timeline_rect: tuple[int, int, int, int]
    buttons: tuple[tuple[str, tuple[int, int, int, int]], ...]


def _point_in_rect(px: float, py: float, rect: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = rect
    return rx <= px <= (rx + rw) and ry <= py <= (ry + rh)


def _fmt_time(frame_idx: int, fps: float) -> str:
    sec = max(0.0, float(frame_idx) / max(1.0, float(fps)))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _initial_win_size(vid_w: int, vid_h: int) -> tuple[int, int]:
    max_vid_h = max(240, _MAX_WIN_H - _TOP_HUD_H - _BOT_HUD_H)
    scale = min(_MAX_WIN_W / max(1, vid_w), max_vid_h / max(1, vid_h))
    win_w = max(_MIN_WIN_W, int(round(vid_w * scale)))
    win_h = max(_MIN_WIN_H, int(round(vid_h * scale)) + _TOP_HUD_H + _BOT_HUD_H)
    return min(_MAX_WIN_W, win_w), min(_MAX_WIN_H, win_h)


def _fit_rect(
    src_w: int,
    src_h: int,
    win_w: int,
    win_h: int,
    *,
    top_pad: int = _TOP_HUD_H,
    bot_pad: int = _BOT_HUD_H,
) -> tuple[int, int, int, int]:
    avail_w = max(64, win_w)
    avail_h = max(64, win_h - top_pad - bot_pad)
    scale = min(avail_w / max(1, src_w), avail_h / max(1, src_h))
    rw = max(32, int(round(src_w * scale)))
    rh = max(32, int(round(src_h * scale)))
    rx = max(0, (avail_w - rw) // 2)
    ry = top_pad + max(0, (avail_h - rh) // 2)
    return rx, ry, min(win_w - rx, rw), min(avail_h - (ry - top_pad), rh)


class _TextSprites:
    """Texto con fuente TrueType (tildes, ñ, ¿¡) vía Pillow, cacheado como sprites RGBA.

    La fuente Hershey de OpenCV no tiene tildes. Cada texto distinto se rasteriza una vez y se
    reutiliza en los siguientes frames, así que dibujar el HUD sigue costando ~1 ms.
    """

    _FONT_CANDIDATES = (
        "DejaVuSans.ttf",
        "NotoSans-Regular.ttf",
        "LiberationSans-Regular.ttf",
        "segoeui.ttf",
        "arial.ttf",
        "Arial.ttf",
        "Helvetica.ttc",
    )

    def __init__(self) -> None:
        self._fonts: dict[int, Any] = {}
        self._sprites: OrderedDict[tuple[str, int, tuple[int, int, int], bool], np.ndarray] = OrderedDict()
        self._baselines: dict[tuple[str, int, tuple[int, int, int], bool], int] = {}
        self._ok = True
        try:
            from PIL import Image, ImageDraw, ImageFont

            self._Image, self._ImageDraw, self._ImageFont = Image, ImageDraw, ImageFont
        except Exception:
            self._ok = False

    @staticmethod
    def px_size(scale: float) -> int:
        return max(9, int(round(scale * 30.0)))

    def _font(self, size: int) -> Any:
        font = self._fonts.get(size)
        if font is not None:
            return font
        for name in self._FONT_CANDIDATES:
            try:
                font = self._ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        if font is None:
            font = self._ImageFont.load_default(size=size)
        self._fonts[size] = font
        return font

    def sprite(self, text: str, scale: float, color: tuple[int, int, int], outline: bool) -> np.ndarray | None:
        if not self._ok or not text:
            return None
        size = self.px_size(scale)
        key = (text, size, tuple(int(c) for c in color), outline)
        cached = self._sprites.get(key)
        if cached is not None:
            self._sprites.move_to_end(key)
            return cached
        try:
            font = self._font(size)
            stroke = 2 if outline else 0
            x0, y0, x1, y1 = font.getbbox(text, stroke_width=stroke)
            ascent = font.getmetrics()[0]
            w = max(1, x1 - min(0, x0) + 2)
            h = max(1, max(y1, ascent + stroke) + 2)
            img = self._Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = self._ImageDraw.Draw(img)
            draw.text(
                (1 - min(0, x0), 1),
                text,
                font=font,
                fill=(*key[2], 255),
                stroke_width=stroke,
                stroke_fill=(0, 0, 0, 255),
            )
            sprite = np.asarray(img, dtype=np.uint8)
            self._sprites[key] = sprite
            # Línea base para alinear como `cv2.putText` (origen abajo a la izquierda).
            self._baselines[key] = ascent + 1
        except Exception:
            self._ok = False
            return None
        if len(self._sprites) > 600:
            old, _ = self._sprites.popitem(last=False)
            self._baselines.pop(old, None)
        return sprite

    def baseline(self, text: str, scale: float, color: tuple[int, int, int], outline: bool) -> int:
        return self._baselines.get((text, self.px_size(scale), tuple(int(c) for c in color), outline), 0)

    def width(self, text: str, scale: float) -> int:
        if not self._ok:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            return int(tw)
        try:
            x0, _, x1, _ = self._font(self.px_size(scale)).getbbox(text)
            return int(x1 - min(0, x0))
        except Exception:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            return int(tw)


_TEXT = _TextSprites()


def _text_width(text: str, scale: float) -> int:
    return _TEXT.width(text, scale)


def _draw_text(
    canvas: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.46,
    color: tuple[int, int, int] = (255, 255, 255),
    *,
    outline: bool = True,
) -> None:
    """Escribe `text` con la línea base en `org` (como `cv2.putText`), con tildes si se puede."""
    sprite = _TEXT.sprite(text, scale, color, outline)
    if sprite is None:
        if outline:
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        return
    base = _TEXT.baseline(text, scale, color, outline)
    x, y = int(org[0]), int(org[1]) - base
    sh, sw = sprite.shape[:2]
    ch, cw = canvas.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cw, x + sw), min(ch, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    spr = sprite[y0 - y : y1 - y, x0 - x : x1 - x]
    alpha = spr[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = (spr[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def _compose_picker_canvas(
    frame_rgb: np.ndarray,
    model: VideoPickerModel,
    masks_by_tid: dict[int, tuple[np.ndarray, float]],
    win_size: tuple[int, int],
    *,
    fps: float = 30.0,
    playing: bool = False,
    status_hint: str = "",
) -> tuple[np.ndarray, PickerUiLayout]:
    """Dibuja el frame, máscaras, línea de tiempo global y botones clicables."""
    win_w, win_h = max(480, int(win_size[0])), max(320, int(win_size[1]))
    fh, fw = frame_rgb.shape[:2]
    rect = _fit_rect(fw, fh, win_w, win_h)
    rx, ry, rw, rh = rect

    # Componer máscaras traslúcidas y contornos sobre el frame antes de escalar a la ventana.
    vis = frame_rgb.copy()
    act_tgt = model.active_target
    for idx, tgt in enumerate(model.shot_targets):
        if tgt.init_frame != model.frame_index:
            continue
        col = _PALETTE_RGB[idx % len(_PALETTE_RGB)]
        m_info = masks_by_tid.get(tgt.target_id)
        if m_info is not None:
            mask_u8, _ = m_info
            fg = mask_u8 > 0
            if np.any(fg):
                alpha = 0.42 if (act_tgt is not None and tgt.target_id == act_tgt.target_id) else 0.26
                tint = np.array(col, dtype=np.float32)
                vis[fg] = np.clip(
                    vis[fg].astype(np.float32) * (1.0 - alpha) + tint * alpha, 0.0, 255.0
                ).astype(np.uint8)
                contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                thick = 2 if (act_tgt is not None and tgt.target_id == act_tgt.target_id) else 1
                cv2.drawContours(vis, contours, -1, col, thick, cv2.LINE_AA)

    interp = cv2.INTER_AREA if (rw < fw or rh < fh) else cv2.INTER_LINEAR
    patch = cv2.resize(vis, (rw, rh), interpolation=interp)
    canvas = np.full((win_h, win_w, 3), _BACKDROP, dtype=np.uint8)
    canvas[ry : ry + rh, rx : rx + rw] = patch

    # Dibujar clics (+ verde / - rojo) y etiqueta de cada personaje en este frame.
    for idx, tgt in enumerate(model.shot_targets):
        if tgt.init_frame != model.frame_index:
            continue
        col = _PALETTE_RGB[idx % len(_PALETTE_RGB)]
        is_act = act_tgt is not None and tgt.target_id == act_tgt.target_id
        for p in tgt.prompts:
            px = rx + int(round(p.x * (rw - 1)))
            py = ry + int(round(p.y * (rh - 1)))
            dot_col = (55, 235, 95) if p.positive else (245, 70, 70)
            rad = 7 if is_act else 5
            cv2.circle(canvas, (px, py), rad + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), rad, dot_col, -1, cv2.LINE_AA)
            sign = "+" if p.positive else "-"
            _draw_text(canvas, sign, (px - 4, py + 4), 0.42, (20, 20, 20))
        if tgt.prompts:
            p0 = tgt.prompts[0]
            lx = rx + int(round(p0.x * (rw - 1))) + 10
            ly = max(_TOP_HUD_H + 16, ry + int(round(p0.y * (rh - 1))) - 10)
            av = model.avatar_for(tgt)
            tag = f"#{idx + 1} {av.name} ({'cuerpo' if tgt.mode == 'body' else 'cabeza'})"
            _draw_text(canvas, tag, (lx, ly), 0.46, col)

    # --- Barra superior: estado del plano, tiempo y personajes ----------------------------
    canvas[:_TOP_HUD_H] = (18, 20, 26)
    cv2.line(canvas, (0, _TOP_HUD_H - 1), (win_w, _TOP_HUD_H - 1), (52, 56, 68), 1)
    sh = model.current_shot
    total_f = model.total_frames
    total_sel, shots_cov = model.summary_counts()
    t_now = _fmt_time(model.frame_index, fps)
    t_end = _fmt_time(max(0, total_f - 1), fps)

    if act_tgt is not None:
        av_name = model.avatar_for(act_tgt).name
        mode_lbl = "cuerpo" if act_tgt.mode == "body" else "cabeza"
        if act_tgt.prompts and act_tgt.init_frame != model.frame_index:
            act_str = (
                f"#{model.active_target_idx + 1} marcado en el frame {act_tgt.init_frame + 1} · "
                f"«+ Pj (N)» añade otro aquí; un clic izquierdo lo mueve al frame {model.frame_index + 1}"
            )
            act_col = (255, 215, 95)
        else:
            act_str = (
                f"Personaje #{model.active_target_idx + 1}/{len(model.shot_targets)} "
                f"[{mode_lbl} · {av_name}] ({len(act_tgt.prompts)} clics)"
            )
            act_col = _PALETTE_RGB[model.active_target_idx % len(_PALETTE_RGB)]
    else:
        act_str = "Sin selección aquí · clic izquierdo para marcar (o avanza con Play, la barra o «Plano >»)"
        act_col = (210, 212, 220)

    header1 = (
        f"Plano {model.shot_pos + 1}/{len(model.shots)}  ·  "
        f"Frame {model.frame_index + 1}/{total_f} ({t_now} / {t_end})  ·  "
        f"Marcados: {total_sel} ({shots_cov}/{len(model.shots)} planos)"
    )
    _draw_text(canvas, header1, (12, 21), 0.47, (245, 248, 255), outline=False)
    _draw_text(canvas, status_hint or act_str, (12, 44), 0.44, act_col, outline=False)

    # --- Barra inferior: línea de tiempo global + botones clicables + atajos ---------------
    bot_y0 = win_h - _BOT_HUD_H
    canvas[bot_y0:] = (18, 20, 26)
    cv2.line(canvas, (0, bot_y0), (win_w, bot_y0), (52, 56, 68), 1)

    buttons: list[tuple[str, tuple[int, int, int, int]]] = []

    # Fila 1: Botón Play/Pausa + Timeline de todo el video.
    tl_y0 = bot_y0 + 8
    tl_h = 22
    play_rect = (12, tl_y0, 78, tl_h)
    buttons.append(("play", play_rect))
    play_fill = (45, 130, 95) if playing else (48, 54, 68)
    cv2.rectangle(canvas, (play_rect[0], play_rect[1]), (play_rect[0] + play_rect[2], play_rect[1] + play_rect[3]), play_fill, -1)
    cv2.rectangle(canvas, (play_rect[0], play_rect[1]), (play_rect[0] + play_rect[2], play_rect[1] + play_rect[3]), (110, 120, 140), 1)
    _draw_text(canvas, "|| Pausa" if playing else "> Play", (play_rect[0] + 9, tl_y0 + 15), 0.42, (245, 248, 255), outline=False)

    tl_x0 = 100
    tl_w = max(80, win_w - tl_x0 - 14)
    timeline_rect = (tl_x0, tl_y0, tl_w, tl_h)
    track_y0 = tl_y0 + 5
    track_y1 = tl_y0 + tl_h - 5
    denom = max(1, total_f - 1)

    for s in model.shots:
        sx0 = tl_x0 + int(round((s.start_frame / max(1, total_f)) * tl_w))
        sx1 = tl_x0 + int(round((s.end_frame / max(1, total_f)) * tl_w))
        sx1 = max(sx0 + 1, sx1)
        has_sel = model.shot_has_selection(s.index)
        is_cur = s.index == sh.index
        if is_cur and has_sel:
            seg_col = (55, 165, 135)
        elif is_cur:
            seg_col = (80, 108, 152)
        elif has_sel:
            seg_col = (38, 112, 95)
        else:
            seg_col = (48, 52, 62)
        cv2.rectangle(canvas, (sx0, track_y0), (sx1, track_y1), seg_col, -1)
        if s.start_frame > 0:
            cv2.line(canvas, (sx0, tl_y0 + 2), (sx0, tl_y0 + tl_h - 2), (24, 26, 32), 2)

    cv2.rectangle(canvas, (tl_x0, track_y0), (tl_x0 + tl_w, track_y1), (95, 105, 125), 1)

    # Marcadores de personajes ya colocados sobre la barra de tiempo (mismo color que su máscara).
    for s in model.shots:
        for pos, tgt in enumerate(model.targets_in_shot(s.index)):
            if not tgt.prompts:
                continue
            mx = tl_x0 + int(round((tgt.init_frame / denom) * tl_w))
            t_col = _PALETTE_RGB[pos % len(_PALETTE_RGB)]
            cv2.circle(canvas, (mx, tl_y0 + tl_h // 2), 4, t_col, -1, cv2.LINE_AA)

    # Cabezal (playhead) actual.
    cur_x = tl_x0 + int(round((model.frame_index / denom) * tl_w))
    cv2.line(canvas, (cur_x, tl_y0), (cur_x, tl_y0 + tl_h), (255, 255, 255), 2)
    cv2.circle(canvas, (cur_x, tl_y0 + tl_h // 2), 6, (70, 225, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cur_x, tl_y0 + tl_h // 2), 6, (255, 255, 255), 1, cv2.LINE_AA)

    # Fila 2: Botones de acción directa (sin depender de combinaciones raras de teclado).
    btn_y = tl_y0 + 30
    btn_h = 24
    av_short = model.avatar_for(act_tgt).name[:11] if act_tgt is not None else model.avatars[0].name[:11]
    mode_short = "Cuerpo" if (act_tgt is None or act_tgt.mode == "body") else "Cabeza"
    specs = [
        ("prev_shot", "< Plano", (44, 48, 60)),
        ("next_shot", "Plano >", (44, 48, 60)),
        ("add_target", "+ Pj (N)", (44, 62, 74)),
        ("cycle_target", "Sig. Pj (Tab)", (44, 48, 60)),
        ("remove_target", "Quitar (Supr)", (68, 42, 46)),
        ("toggle_mode", f"Modo: {mode_short} (M)", (44, 48, 60)),
        ("cycle_avatar", f"Avatar: {av_short} (A)", (44, 48, 60)),
        ("undo", "Deshacer (Z)", (44, 48, 60)),
        ("confirm", "Listo (Enter)", (38, 130, 88)),
    ]
    bx = 12
    for action, label, bg_col in specs:
        bw = _text_width(label, 0.39) + 16
        if bx + bw > win_w - 8:
            break
        b_rect = (bx, btn_y, bw, btn_h)
        buttons.append((action, b_rect))
        cv2.rectangle(canvas, (bx, btn_y), (bx + bw, btn_y + btn_h), bg_col, -1)
        cv2.rectangle(canvas, (bx, btn_y), (bx + bw, btn_y + btn_h), (96, 104, 122), 1)
        _draw_text(canvas, label, (bx + 8, btn_y + 16), 0.39, (245, 248, 255), outline=False)
        bx += bw + 6

    # Fila 3: Atajos compatibles con teclado español.
    # Sin flechas Unicode: no todas las fuentes del sistema las traen.
    controls = (
        "Clic izq.: marcar · Clic der.: excluir · Espacio: play · Izq./Der. o rueda: frames "
        "(Shift rápido) · Arriba/Abajo: planos · Z o Retroceso: deshacer · S: vaciar plano · "
        "Esc dos veces: salir sin guardar"
    )
    if _text_width(controls, 0.38) > win_w - 20:
        controls = (
            "Clic izq./der.: marcar/excluir · Espacio: play · Izq./Der.: frames · "
            "Arriba/Abajo: planos · Z: deshacer · Esc dos veces: salir"
        )
    _draw_text(canvas, controls, (12, win_h - 8), 0.38, (205, 210, 222), outline=False)
    return canvas, PickerUiLayout(rect, timeline_rect, tuple(buttons))


def pick_video_targets(
    video_path: Path,
    shots: list[Shot],
    avatars: list[AvatarOption],
    *,
    default_mode: SwapMode = "body",
    initial_targets: list[TargetSpec] | None = None,
    models_dir: Path | None = None,
    prefer_gpu: bool = True,
) -> list[TargetSpec] | None:
    """Abre la ventana GLFW de selección multi-personaje; devuelve `TargetSpec`s o `None` si cancela."""
    ensure_models(keys=list(SAM21_MODEL_KEYS), models_dir=models_dir)
    model = VideoPickerModel(
        shots,
        avatars,
        default_mode=default_mode,
        initial_targets=initial_targets,
    )

    emb_cache: OrderedDict[int, FrameEmbedding] = OrderedDict()
    frame_cache: OrderedDict[int, np.ndarray] = OrderedDict()
    mask_cache: dict[tuple[int, int, tuple[tuple[float, float, bool], ...]], tuple[np.ndarray, float]] = {}

    def _get_frame(reader: VideoFrameReader, f_idx: int) -> np.ndarray:
        if f_idx in frame_cache:
            frame_cache.move_to_end(f_idx)
            return frame_cache[f_idx]
        rgb = reader.read_frame_rgb(f_idx)
        if rgb is None:
            rgb = np.zeros((max(64, reader.height), max(64, reader.width), 3), dtype=np.uint8)
        frame_cache[f_idx] = rgb
        if len(frame_cache) > 24:
            frame_cache.popitem(last=False)
        return rgb

    def _get_emb(seg: Sam21VideoSegmenter, f_idx: int, rgb: np.ndarray) -> FrameEmbedding:
        if f_idx in emb_cache:
            emb_cache.move_to_end(f_idx)
            return emb_cache[f_idx]
        emb = seg.encode_frame(rgb)
        emb_cache[f_idx] = emb
        if len(emb_cache) > 6:
            emb_cache.popitem(last=False)
        return emb

    def _mask_key(f_idx: int, tgt: PickedTarget) -> tuple[int, int, tuple[tuple[float, float, bool], ...]]:
        return (f_idx, tgt.target_id, tuple((round(p.x, 4), round(p.y, 4), p.positive) for p in tgt.prompts))

    def _needs_encode(f_idx: int, targets: list[PickedTarget]) -> bool:
        """True si mostrar las máscaras de este frame obliga a codificarlo con SAM 2.1."""
        if f_idx in emb_cache:
            return False
        return any(
            t.prompts and t.init_frame == f_idx and _mask_key(f_idx, t) not in mask_cache for t in targets
        )

    def _compute_masks(
        seg: Sam21VideoSegmenter, f_idx: int, rgb: np.ndarray, targets: list[PickedTarget]
    ) -> dict[int, tuple[np.ndarray, float]]:
        out: dict[int, tuple[np.ndarray, float]] = {}
        for tgt in targets:
            if not tgt.prompts or tgt.init_frame != f_idx:
                continue
            key = _mask_key(f_idx, tgt)
            if key not in mask_cache:
                emb = _get_emb(seg, f_idx, rgb)  # Solo se codifica si falta alguna máscara
                mask_cache[key] = seg.predict_mask_from_points(emb, tgt.prompts)
                if len(mask_cache) > 48:
                    mask_cache.pop(next(iter(mask_cache)))
            out[tgt.target_id] = mask_cache[key]
        return out

    with (
        VideoFrameReader(video_path) as reader,
        Sam21VideoSegmenter(models_dir, prefer_gpu=prefer_gpu, load_memory_modules=False) as seg,
    ):
        win_init = _initial_win_size(reader.width, reader.height)
        title = "Curituber Video · Selecciona personaje(s) · Espacio: Play/Pausa · Enter: Listo"
        with GlfwWindow(*win_init, title=title, vsync=True, app_id="curituber") as window:
            quad = TexturedQuadRenderer(window.ctx, *win_init)
            confirmed = False
            playing = False
            last_play_t = time.perf_counter()
            prev_left = False
            prev_right = False
            dragging_timeline = False
            hold_dir = 0
            hold_start = 0.0
            last_repeat = 0.0
            layout = PickerUiLayout((0, 0, win_init[0], win_init[1]), (0, 0, 1, 1), ())
            status_hint = ""
            esc_armed_at = 0.0  # Esc pulsado una vez con selección hecha: falta confirmar
            pending_encode = -1  # Frame cuya máscara se calcula en la siguiente vuelta
            cancelled = False

            def _toggle_play() -> None:
                nonlocal playing, last_play_t
                if not playing and model.frame_index >= model.total_frames - 1:
                    model.seek_frame(0)
                playing = not playing
                last_play_t = time.perf_counter()

            def _try_confirm() -> None:
                nonlocal confirmed, status_hint, playing
                playing = False
                if model.build_targets():
                    confirmed = True
                else:
                    status_hint = "Haz al menos un clic izquierdo sobre un personaje antes de confirmar."

            def _run_button(action: str) -> None:
                nonlocal playing, status_hint
                if action == "play":
                    _toggle_play()
                    return
                playing = False
                status_hint = ""
                if action == "prev_shot":
                    model.prev_shot()
                elif action == "next_shot":
                    model.next_shot()
                elif action == "add_target":
                    model.add_target()
                elif action == "cycle_target":
                    model.cycle_target()
                elif action == "remove_target":
                    _remove_target()
                elif action == "toggle_mode":
                    model.toggle_mode()
                elif action == "cycle_avatar":
                    model.cycle_avatar()
                elif action == "undo":
                    _undo()
                elif action == "confirm":
                    _try_confirm()

            def _undo() -> None:
                nonlocal status_hint
                done = model.undo()
                status_hint = f"Deshecho: {done}." if done else "No hay nada que deshacer."

            def _remove_target() -> None:
                nonlocal status_hint
                had = model.active_target is not None
                model.remove_active_target()
                status_hint = "Personaje quitado · Z para deshacer." if had else ""

            def _request_exit() -> None:
                """Esc o el botón ✕: con selección hecha, hay que confirmarlo con un segundo Esc."""
                nonlocal cancelled, esc_armed_at, status_hint, playing
                playing = False
                t_now = time.perf_counter()
                if not model.has_selection() or (esc_armed_at and t_now - esc_armed_at <= 3.0):
                    cancelled = True
                    return
                esc_armed_at = t_now
                status_hint = "Pulsa Esc otra vez para salir SIN guardar la selección (Enter la guarda)."

            while not confirmed and not cancelled:
                win_w, win_h = window.window_size()
                now = time.perf_counter()

                # Q ya no cierra (se pulsaba sin querer); Esc pide confirmación si hay clics.
                if window.close_requested():
                    window.cancel_close()
                    _request_exit()
                if window.key_just_pressed(glfw.KEY_ESCAPE):
                    _request_exit()
                if cancelled:
                    break
                if esc_armed_at and now - esc_armed_at > 3.0:
                    esc_armed_at = 0.0
                    if status_hint.startswith("Pulsa Esc otra vez"):
                        status_hint = ""

                if window.key_just_pressed(glfw.KEY_SPACE):
                    _toggle_play()

                # Navegación de planos (teclas estándar en español + RePág/AvPág + corchetes).
                if (
                    window.key_just_pressed(glfw.KEY_DOWN)
                    or window.key_just_pressed(glfw.KEY_PAGE_DOWN)
                    or window.key_just_pressed(glfw.KEY_RIGHT_BRACKET)
                ):
                    playing = False
                    model.next_shot()
                    status_hint = ""
                if (
                    window.key_just_pressed(glfw.KEY_UP)
                    or window.key_just_pressed(glfw.KEY_PAGE_UP)
                    or window.key_just_pressed(glfw.KEY_LEFT_BRACKET)
                ):
                    playing = False
                    model.prev_shot()
                    status_hint = ""

                # Avance/retroceso de frames (toque rápido o mantener pulsado).
                fast = window.key_down(glfw.KEY_LEFT_SHIFT) or window.key_down(glfw.KEY_RIGHT_SHIFT)
                step_sz = max(12, int(round(reader.fps))) if fast else 5
                just_r = window.key_just_pressed(glfw.KEY_RIGHT)
                just_l = window.key_just_pressed(glfw.KEY_LEFT)
                if just_r:
                    playing = False
                    model.step_frame(step_sz)
                    hold_dir, hold_start, last_repeat = 1, now, now
                elif just_l:
                    playing = False
                    model.step_frame(-step_sz)
                    hold_dir, hold_start, last_repeat = -1, now, now
                elif hold_dir == 1 and window.key_down(glfw.KEY_RIGHT):
                    if (now - hold_start) >= 0.28 and (now - last_repeat) >= 0.055:
                        model.step_frame(step_sz)
                        last_repeat = now
                elif hold_dir == -1 and window.key_down(glfw.KEY_LEFT):
                    if (now - hold_start) >= 0.28 and (now - last_repeat) >= 0.055:
                        model.step_frame(-step_sz)
                        last_repeat = now
                else:
                    hold_dir = 0

                if window.key_just_pressed(glfw.KEY_PERIOD):
                    playing = False
                    model.step_frame(1)
                if window.key_just_pressed(glfw.KEY_COMMA):
                    playing = False
                    model.step_frame(-1)

                scroll = window.consume_scroll()
                if abs(scroll) > 1e-4:
                    playing = False
                    model.step_frame(int(round(-scroll * 4.0)) or (-1 if scroll > 0 else 1))

                # Gestión de personajes, modo y avatar.
                if window.key_just_pressed(glfw.KEY_N):
                    playing = False
                    model.add_target()
                    status_hint = ""
                if window.key_just_pressed(glfw.KEY_TAB):
                    playing = False
                    model.cycle_target()
                    status_hint = ""
                if window.key_just_pressed(glfw.KEY_DELETE):
                    playing = False
                    _remove_target()
                if window.key_just_pressed(glfw.KEY_S):
                    playing = False
                    had_sel = bool(model.shot_targets)
                    model.clear_shot()
                    status_hint = "Plano vaciado · Z para deshacer." if had_sel else ""
                if window.key_just_pressed(glfw.KEY_Z) or window.key_just_pressed(glfw.KEY_BACKSPACE):
                    playing = False
                    _undo()
                if window.key_just_pressed(glfw.KEY_M):
                    model.toggle_mode()
                    status_hint = ""
                if window.key_just_pressed(glfw.KEY_A):
                    model.cycle_avatar()
                    status_hint = ""
                for digit in range(1, 10):
                    if window.key_just_pressed(glfw.KEY_0 + digit):
                        model.set_avatar_slot(digit)
                        status_hint = ""

                # Ratón: botones, barra de tiempo o clics +/- sobre el video.
                left_now = window.mouse_down(glfw.MOUSE_BUTTON_LEFT)
                right_now = window.mouse_down(glfw.MOUSE_BUTTON_RIGHT)
                clicked_pos = left_now and not prev_left
                clicked_neg = right_now and not prev_right
                prev_left, prev_right = left_now, right_now
                if not left_now:
                    dragging_timeline = False

                if clicked_pos or clicked_neg or dragging_timeline:
                    cx, cy = window.cursor_fraction()
                    px, py = cx * win_w, cy * win_h
                    handled_ui = False
                    if clicked_pos:
                        for action, b_rect in layout.buttons:
                            if _point_in_rect(px, py, b_rect):
                                _run_button(action)
                                handled_ui = True
                                break
                        if (not handled_ui) and _point_in_rect(px, py, layout.timeline_rect):
                            dragging_timeline = True
                            playing = False
                            handled_ui = True

                    if dragging_timeline:
                        tx, _, tw, _ = layout.timeline_rect
                        frac = max(0.0, min(1.0, (px - tx) / max(1, tw)))
                        model.seek_frame(int(round(frac * max(0, model.total_frames - 1))))
                        status_hint = ""
                        handled_ui = True

                    if (not handled_ui) and (clicked_pos or clicked_neg):
                        rx, ry, rw, rh = layout.video_rect
                        if _point_in_rect(px, py, layout.video_rect):
                            playing = False
                            u = (px - rx) / max(1, rw)
                            v = (py - ry) / max(1, rh)
                            model.add_point(u, v, positive=clicked_pos)
                            status_hint = model.last_notice

                if window.key_just_pressed(glfw.KEY_ENTER) or window.key_just_pressed(glfw.KEY_KP_ENTER):
                    _try_confirm()

                if playing and not confirmed:
                    frame_dt = 1.0 / max(1.0, float(reader.fps))
                    steps = int((now - last_play_t) / frame_dt)
                    if steps > 0:
                        last_play_t += steps * frame_dt
                        if model.frame_index + steps >= model.total_frames - 1:
                            model.seek_frame(model.total_frames - 1)
                            playing = False
                        else:
                            model.seek_frame(model.frame_index + steps)

                rgb = _get_frame(reader, model.frame_index)
                hint = status_hint
                if pending_encode != model.frame_index and _needs_encode(model.frame_index, model.shot_targets):
                    # Codificar un frame con SAM 2.1 tarda ~1 s en CPU: primero se muestra el
                    # aviso y en la siguiente vuelta se calcula (la ventana no parece colgada).
                    pending_encode = model.frame_index
                    masks_by_tid = {}
                    hint = "Calculando máscara con SAM 2.1…"
                else:
                    masks_by_tid = _compute_masks(seg, model.frame_index, rgb, model.shot_targets)
                    pending_encode = -1
                canvas, layout = _compose_picker_canvas(
                    rgb,
                    model,
                    masks_by_tid,
                    (win_w, win_h),
                    fps=reader.fps,
                    playing=playing,
                    status_hint=hint,
                )
                window.begin_frame()
                quad.draw_rgb(canvas)
                window.end_frame()

            quad.release()

    return model.build_targets() if confirmed else None
