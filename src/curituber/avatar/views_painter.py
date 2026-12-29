"""Pintura que funde las vistas reales del personaje según hacia dónde mira cada zona."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from curituber.avatar.body_grid import BodyGrid
from curituber.avatar.charts import Chart, ChartAtlas, unfold
from curituber.avatar.finger_capsules import HandFingerMesh
from curituber.avatar.parts import ARMS, HEAD, LEGS, TORSO
from curituber.avatar.sculpt import Sheet
from curituber.avatar.side_profile import SideProfile
from curituber.avatar.surface import local_radius
from curituber.avatar.view_align import BackAlignment
from curituber.avatar.view_colors import match_views

_TURN = (0.72, 0.90)  # |normal.x| entre los que el perfil va sustituyendo a la vista principal
_EDGE = (0.65, 0.95)  # Giro de la normal entre el que frente y espalda empiezan a mezclarse
_WIDE_M = (0.02, 0.035)  # Una pieza más fina (cuerno, oreja) no se pinta con el perfil
_EDGE_ROWS = 2.0  # Suavizado de las transiciones, en celdas

LIMBS = (*ARMS, *LEGS)  # Cilindros: su canto puede mirar hacia arriba o abajo, no solo a los lados


def _ramp(value: np.ndarray, span: tuple[float, float]) -> np.ndarray:
    t = np.clip((value - span[0]) / (span[1] - span[0]), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bleed_colors(rgba: np.ndarray) -> np.ndarray:
    """Extiende el dibujo (H, W, 3) sobre el fondo con el color más cercano.

    Así un desajuste de unos píxeles entre vistas muestra dibujo y nunca el fondo.
    """
    solid = rgba[:, :, 3] >= 230
    # El filo trae algo de fondo mezclado; las piezas muy finas se respetan enteras.
    core = ndimage.binary_erosion(solid, iterations=3)
    thin = solid & ~ndimage.binary_dilation(core, iterations=5)
    solid = core | thin
    if not solid.any():
        return rgba[:, :, :3]
    rows, cols = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    return rgba[rows, cols, :3]


def _rim_closeness(
    sheet: Sheet, chart: Chart, soft: float, cells: np.ndarray | None = None
) -> np.ndarray | None:
    """1 sobre el canto de la lámina y 0 a `soft` texels de él; None si no tiene canto.

    `cells` (v,) bool limita qué celdas del canto cuentan.
    """
    if sheet.rim is None:
        return None
    rim = np.zeros(sheet.mask.shape, dtype=np.float32)
    rim[sheet.mask] = sheet.rim if cells is None else sheet.rim & cells
    on_rim = chart.spread(rim) > 0.5
    if not on_rim.any():
        return None
    far = cv2.distanceTransform((~on_rim).astype(np.uint8), cv2.DIST_L2, 5)
    return 1.0 - _ramp(far, (0.0, soft))


def _toward_rim(
    turn: np.ndarray, sheet: Sheet, head: np.ndarray, chart: Chart, soft: float
) -> np.ndarray:
    """Lleva |turn| hasta 1 junto al canto de la cabeza que mira de lado.

    Ahí se juntan la lámina delantera y la trasera, y deben pintar lo mismo: mitad frente,
    mitad espalda y el perfil entero. Con el giro suavizado el canto se quedaba en ~0.8 y lo
    que faltaba lo ponía cada lámina de su foto, así que se veía una costura en el cachete.
    Solo en la cabeza (`head`, por celda): en las piernas, el perfil entero en el canto
    arrastra los trazos del contorno del dibujo de perfil.
    """
    # Solo el canto de los lados: el de arriba de la cabeza no mira hacia ningún perfil.
    sides = (np.abs(sheet.normals[:, 0]) > 0.5) & head[sheet.mask]
    near = _rim_closeness(sheet, chart, soft, sides)
    if near is None:
        return turn
    return np.sign(turn) * np.maximum(np.abs(turn), near)


def _sample(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    at = ((u * w - 0.5).astype(np.float32), (v * h - 0.5).astype(np.float32))
    return cv2.remap(image, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class ViewsPainter:
    """Despliega cada lámina y la pinta con la vista que mejor la muestra."""

    def __init__(
        self,
        body: BodyGrid,
        front_rgba: np.ndarray,
        back_rgba: np.ndarray,
        alignment: BackAlignment | None,
        sides: dict[str, tuple[np.ndarray, SideProfile]],
    ) -> None:
        """`sides` relaciona 'left'/'right' con la imagen RGBA del perfil y sus medidas."""
        self._body = body
        self._front = bleed_colors(front_rgba)
        self._alignment = alignment
        # Espalda y perfiles con la luz del frente, para que no haya escalones de tono.
        self._back, matched = match_views(
            body,
            self._front,
            bleed_colors(back_rgba),
            alignment.locate if alignment is not None else None,
            {name: (bleed_colors(rgba), p) for name, (rgba, p) in sides.items()},
        )
        self._sides = {name: (matched[name], p) for name, (_, p) in sides.items()}
        self._density = front_rgba.shape[0] / body.fg.shape[0]
        self._charts = ChartAtlas()

    @property
    def size(self) -> tuple[float, float]:
        return float(self._charts.width), float(self._charts.height)

    @property
    def atlas(self) -> np.ndarray:
        return self._charts.image()

    def paint(self, sheet: Sheet) -> np.ndarray:
        body, mask = self._body, sheet.mask
        chart = unfold(mask, sheet.z / body.cell_m, self._density)
        u, v = chart.spread(body.u), chart.spread(body.v)
        turn = np.zeros(mask.shape, dtype=np.float32)
        turn[mask] = sheet.normals[:, 0]
        turn = chart.spread(turn)
        soft = _EDGE_ROWS * self._density
        head = body.parts.labels == HEAD
        turn = _toward_rim(cv2.GaussianBlur(turn, (0, 0), soft / 2.0), sheet, head, chart, soft)
        sideways = np.abs(turn)

        front = _sample(self._front, u, v).astype(np.float32)
        back_u, back_v = self._behind(sheet)
        back = _sample(self._back, chart.spread(back_u), chart.spread(back_v)).astype(np.float32)
        main, other = (back, front) if sheet.is_back or sheet.is_covered else (front, back)
        color = main
        if not sheet.is_covered:
            mix = _ramp(self._away(sheet, chart, soft) if sheet.part in LIMBS else sideways, _EDGE)
            # En el canto las dos láminas pintan lo mismo (mitad frente, mitad espalda) en
            # todas las partes. Con solo |normal.x| el canto de brazos, piernas y hombros se
            # quedaba entre 0 y 0.4, cada lámina ponía su foto y se veía una línea recta.
            near = _rim_closeness(sheet, chart, soft)
            if near is not None:
                mix = np.maximum(mix, near)
            color = main + (other - main) * 0.5 * mix[:, :, None]

        # De perfil los brazos tapan el torso, así que solo sirve para cabeza y piernas.
        if self._sides and (sheet.part in (HEAD, TORSO) or sheet.part in LEGS):
            color = self._add_sides(color, sheet, chart, turn, soft)

        # La malla 3D ya viene contorneada a la silueta: mantener alpha=255 sella la costura
        # frente/espalda.
        alpha = np.full(u.shape, 255, dtype=np.uint8)
        x, y = self._charts.add(np.dstack([np.clip(color, 0, 255).astype(np.uint8), alpha]))
        return chart.texel_xy + (x, y)

    def paint_fingers(self, part: int, fingers: HandFingerMesh) -> np.ndarray:
        """Pinta cada cápsula 3D de dedo fundiendo palma (frente) y dorso (espalda) en el atlas."""
        n_f, n_rings, n_cols = fingers.ring_grid
        f_uv = fingers.front_uv.reshape(n_f, n_rings, n_cols, 2)
        dor = fingers.dorsal.reshape(n_f, n_rings, n_cols)
        if self._alignment is not None:
            b_uv = self._alignment.locate_uv(part, fingers.front_uv).reshape(
                n_f, n_rings, n_cols, 2
            )
        else:
            b_uv = f_uv

        patch_w, patch_h = 24, 48
        row_t = np.linspace(0.5, patch_h - 0.5, n_rings, dtype=np.float32)
        col_t = np.linspace(0.5, patch_w - 0.5, n_cols, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(col_t, row_t)
        base_xy = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

        out_uvs = []
        for fi in range(n_f):
            uf = cv2.resize(f_uv[fi, :, :, 0], (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
            vf = cv2.resize(f_uv[fi, :, :, 1], (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
            ub = cv2.resize(b_uv[fi, :, :, 0], (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
            vb = cv2.resize(b_uv[fi, :, :, 1], (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
            dw = cv2.resize(dor[fi], (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)

            c_front = _sample(self._front, uf, vf).astype(np.float32)
            c_back = _sample(self._back, ub, vb).astype(np.float32)
            col = np.clip(c_front + (c_back - c_front) * dw[:, :, None], 0, 255).astype(np.uint8)
            rgba = np.dstack([col, np.full((patch_h, patch_w), 255, dtype=np.uint8)])
            ox, oy = self._charts.add(rgba)
            out_uvs.append(base_xy + (ox, oy))
        return np.concatenate(out_uvs, axis=0)

    def _away(self, sheet: Sheet, chart: Chart, soft: float) -> np.ndarray:
        """Cuánto se aparta cada zona de mirar a la cámara, hacia cualquier lado (0..1).

        Un brazo es un cilindro que puede ir en cualquier dirección: su canto mira hacia
        arriba y hacia abajo, no a los lados. En cabeza y torso no se usa: lo que mira hacia
        abajo (bajo la barbilla) no está junto al canto y no debe tomar color de la espalda.
        """
        away = np.zeros(sheet.mask.shape, dtype=np.float32)
        away[sheet.mask] = np.hypot(sheet.normals[:, 0], sheet.normals[:, 1])
        return cv2.GaussianBlur(chart.spread(away), (0, 0), soft / 2.0)

    def _behind(self, sheet: Sheet) -> tuple[np.ndarray, np.ndarray]:
        """Posición en la vista de espaldas de cada celda de la lámina."""
        if self._alignment is None:
            return self._body.u, self._body.v
        located = self._alignment.locate(sheet.part, sheet.mask)
        u, v = np.zeros_like(self._body.u), np.zeros_like(self._body.v)
        u[sheet.mask], v[sheet.mask] = located.T
        return u, v

    def _add_sides(
        self, color: np.ndarray, sheet: Sheet, chart: Chart, turn: np.ndarray, soft: float
    ) -> np.ndarray:
        """Funde el perfil en las zonas de la lámina que miran hacia ese lado."""
        body = self._body
        edt = cv2.distanceTransform(sheet.mask.astype(np.uint8), cv2.DIST_L2, 5)
        wide = chart.spread(_ramp(local_radius(edt) * body.cell_m, _WIDE_M))
        if sheet.part == TORSO:
            head_only = chart.spread((body.parts.labels == HEAD).astype(np.float32))
            wide = wide * cv2.GaussianBlur(head_only, (0, 0), soft)
        for name, facing in (("left", turn), ("right", -turn)):
            # Si solo hay un perfil, vale para los dos lados.
            image, profile = self._sides.get(name) or next(iter(self._sides.values()))
            grid_u, grid_v = profile.locate(body.v, sheet.z)
            side_u, side_v = chart.spread(grid_u), chart.spread(grid_v)
            seen = profile.shows_body(side_u, side_v).astype(np.uint8)
            seen = cv2.erode(seen, np.ones((5, 5), np.uint8)).astype(np.float32)
            weight = _ramp(facing, _TURN) * wide * cv2.GaussianBlur(seen, (0, 0), soft)
            color = color + (_sample(image, side_u, side_v) - color) * weight[:, :, None]
        return color
