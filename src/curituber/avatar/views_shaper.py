"""Volumen a partir de los perfiles reales del personaje."""

from __future__ import annotations

import cv2
import numpy as np

from curituber.avatar.body_grid import BodyGrid
from curituber.avatar.landmarks import CharacterLayout
from curituber.avatar.parts import ARMS, HEAD, LEGS
from curituber.avatar.side_profile import SideProfile
from curituber.avatar.surface import local_radius
from curituber.core.math3d import smoothstep

_FLATTEST = 1.7  # Grosor máximo de una pieza respecto a su ancho: cuernos, mechones, orejas
_HAND_RATIO = 0.7  # Las manos son más planas que el brazo
_FOOT_START = 1.85  # Avance de la pierna a partir del cual es pie, que sí es más largo que ancho
_SOLE_ROWS = 0.06  # Parte baja de la silueta que apoya en el suelo
_RELIEF_M = 0.02  # Detalle de la cara delantera según la profundidad estimada
_ROW_SMOOTH_TAPS = 7  # Filas que se promedian al redondear la cabeza de lado a lado
_HEAD_SOFT_CELLS = 1.5  # Transición, en celdas, entre la cabeza y lo que la rodea


class ViewsShaper:
    """Da a cada parte el grosor que se ve de perfil y la redondea hacia los bordes."""

    def __init__(
        self,
        body: BodyGrid,
        profiles: list[SideProfile],
        depth: np.ndarray,
        layout: CharacterLayout,
    ) -> None:
        gh, gw = body.fg.shape
        self._body = body
        self._depth = cv2.resize(depth.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        measured = [profile.depth_at(body.v) for profile in profiles]
        self._ahead, self._behind = (
            (np.mean(side, axis=0) for side in zip(*measured)) if measured else (None, None)
        )
        # 1 en la cabeza de la barbilla hacia arriba y 0 en los hombros y el resto del cuerpo.
        shoulders_v = max(0.5 * (layout.sh_l[1] + layout.sh_r[1]), layout.chin_y + 1e-3)
        is_head = (body.parts.labels == HEAD).astype(np.float32)
        # Promedio solo entre celdas del personaje: el fondo no es "no cabeza", y si contara,
        # el borde de la cabeza valdría ~0.6 a saltos y su canto saldría en zigzag.
        drawn = body.fg.astype(np.float32)
        soft_head = cv2.GaussianBlur(is_head, (0, 0), _HEAD_SOFT_CELLS) / np.maximum(
            cv2.GaussianBlur(drawn, (0, 0), _HEAD_SOFT_CELLS), 1e-6
        )
        self._head = drawn * soft_head * (1.0 - smoothstep(body.v, layout.chin_y, shoulders_v))

    def heights(
        self, part: int, mask: np.ndarray, context: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        edt = self._edge_distance(context, standing=part in LEGS)
        radius = np.maximum(1.0, local_radius(edt))
        dome = _round(edt / radius)
        centre = None
        if part not in ARMS and self._ahead is not None and np.any(self._head[mask] > 0.0):
            head = self._head
            head_dome, half = self._head_dome(context)
            dome = head * head_dome + (1.0 - head) * dome
            radius = head * half + (1.0 - head) * radius
            centre = head * self._head_centre()
        ahead, behind = self._thickness(part, radius * self._body.cell_m, centre)

        bump = (self._depth - float(np.median(self._depth[mask]))) * _RELIEF_M
        relief = bump * np.clip(edt / 4.0, 0.0, 1.0)
        rim = cv2.erode(context.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
        if centre is None:
            front = np.maximum(0.0, ahead * dome + relief)
            back = -behind * dome
            front[rim] = back[rim] = 0.0
        else:
            # El contorno de la cabeza (lo más ancho, donde las orejas) queda a la altura de su
            # centro y no en el plano de los hombros: si no, la cara de una cabeza adelantada
            # sale en punta, con los cachetes cayendo hacia las orejas.
            front = centre + np.maximum(0.0, (ahead - centre) * dome + relief)
            back = centre - (behind + centre) * dome
            front[rim] = back[rim] = centre[rim]
        return front.astype(np.float32), back.astype(np.float32)

    def _head_centre(self) -> np.ndarray:
        """Cuánto va la cabeza por delante del eje de los hombros, en metros, a cada altura.

        Solo hacia delante: por detrás, alas, pelo o capas engordan el perfil y llevarían el
        centro hacia atrás.
        """
        assert self._ahead is not None and self._behind is not None
        return np.maximum(0.0, 0.5 * (self._ahead - self._behind))

    def _thickness(
        self, part: int, width_m: np.ndarray, centre: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Grosor (delante, detrás) en metros, con tope según el ancho de la pieza.

        `centre` es, en la cabeza, la profundidad de su centro (`_head_centre` por su peso);
        None si la pieza no toca la cabeza.
        """
        progress = self._body.parts.progress
        if part in ARMS or self._ahead is None:
            # De perfil un brazo separado del cuerpo se confunde con él: se supone redondo.
            is_hand = (part in ARMS) & (progress > 2.0)
            thick = np.where(is_hand, _HAND_RATIO, 1.0) * width_m
            return thick, thick
        limit = _FLATTEST * width_m
        if part in LEGS:
            limit = np.where(progress > _FOOT_START, np.inf, limit)
        ahead, behind = np.minimum(self._ahead, limit), np.minimum(self._behind, limit)
        if centre is not None:
            # El perfil se mide desde el eje de los hombros, pero la cabeza suele ir adelantada:
            # medida desde ahí, la barbilla parecería más gruesa de lo que es su ancho y el
            # tope la hundiría. En la cabeza el tope se cuenta desde su centro, a los dos lados.
            ahead = centre + np.minimum(self._ahead - centre, limit)
            behind = np.minimum(self._behind + centre, limit) - centre
        return ahead, behind

    def _head_dome(self, context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Redondeo (0..1) de la cabeza y medio ancho, en celdas, de cada fila.

        El perfil lateral ya redondea la coronilla; si además se redondeara hacia el borde de
        arriba de la silueta, la cabeza acabaría en punta. Manda lo más estrecho de: un óvalo
        de lado a lado a cada altura (una esfera en rodajas) y el redondeo hacia la mandíbula,
        donde el perfil lateral no se cierra porque sigue hacia el cuello.
        """
        across, half = _row_spans(context)
        crown = self._crown_columns(context)
        open_top = self._edge_distance(context, standing=False, crown=crown)
        # Las dos se miden con el medio ancho de cada fila. Con el radio del mayor círculo
        # cercano (el de los pómulos, o el del pecho bajo la barbilla), la mitad baja de la
        # cara, más estrecha, se redondearía de más y los cachetes se hundirían.
        dome = np.minimum(
            _smooth_rows(_round(across / half), context),
            _round(open_top / half),
        )
        return dome, half

    def _crown_columns(self, context: np.ndarray) -> np.ndarray:
        """Columnas cuya celda más alta es cabeza: ahí el borde de arriba es la coronilla."""
        top = context.argmax(axis=0)
        cols = np.arange(context.shape[1])
        return context.any(axis=0) & (self._body.parts.labels[top, cols] == HEAD)

    @staticmethod
    def _edge_distance(
        context: np.ndarray, *, standing: bool, crown: np.ndarray | None = None
    ) -> np.ndarray:
        """Celdas hasta el borde; la suela no cuenta, o los pies serían globos.

        Tampoco cuenta el borde de arriba de las columnas `crown`: abiertas hacia arriba (el
        borde de la imagen no es borde), solo se redondean de lado a lado y hacia abajo.
        """
        gh, gw = context.shape
        pad = max(2, gh // 8)
        tall = np.vstack([context, np.zeros((pad, gw), dtype=bool)]).astype(np.uint8)
        if standing and context.any():
            lowest = gh - 1 - context[::-1].argmax(axis=0)
            ground = np.flatnonzero(context.any(axis=1))[-1]
            for col in np.flatnonzero(context.any(axis=0) & (lowest > ground - _SOLE_ROWS * gh)):
                tall[lowest[col] :, col] = 1
        if crown is not None:
            top = np.where(crown, context.argmax(axis=0), 0)
            tall[:gh][np.arange(gh)[:, None] < top[None, :]] = 1
        edt = cv2.distanceTransform(tall, cv2.DIST_L2, 5)[:gh]
        return np.maximum(0.0, edt - 1.0)


def _round(t: np.ndarray) -> np.ndarray:
    """Cuarto de círculo: 0 en el borde (t=0) y 1 a partir del radio (t>=1)."""
    return np.sqrt(np.maximum(0.0, 1.0 - (1.0 - np.clip(t, 0.0, 1.0)) ** 2))


def _smooth_rows(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Suaviza de arriba a abajo dentro de `mask`: cada fila mide su ancho en celdas enteras
    y, sin esto, el salto de una fila a la siguiente se vería como franjas."""
    weight = mask.astype(np.float32)
    across, down = np.ones((1, 1)), cv2.getGaussianKernel(_ROW_SMOOTH_TAPS, -1)
    summed = cv2.sepFilter2D(values.astype(np.float32) * weight, -1, across, down)
    counted = cv2.sepFilter2D(weight, -1, across, down)
    return summed / np.maximum(counted, 1e-6)


def _row_spans(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Por celda: distancia al borde dentro de su fila y medio ancho del tramo de esa fila."""
    cols = np.arange(mask.shape[1])
    # Índice del último hueco a la izquierda y del primero a la derecha de cada celda.
    gap_left = np.maximum.accumulate(np.where(mask, -1, cols), axis=1)
    gap_right = np.minimum.accumulate(np.where(mask, mask.shape[1], cols)[:, ::-1], axis=1)[:, ::-1]
    left, right = cols - gap_left, gap_right - cols
    across = np.maximum(0, np.minimum(left, right) - 1)  # 0 en la celda del borde, como `edt`
    half = np.maximum(1.0, 0.5 * (left + right) - 1.0)  # Del borde al centro del tramo
    return across.astype(np.float32), half.astype(np.float32)
