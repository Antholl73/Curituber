"""Avisos al importar: explican por qué una imagen dará un avatar pobre y qué hacer."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from curituber.avatar.character_views import CharacterViews
from curituber.avatar.landmarks import LEFT_ARM_LIMB, RIGHT_ARM_LIMB, CharacterLayout
from curituber.avatar.parts import TORSO, BodyParts

_MAX_HOLES = 0.12  # Fracción de la silueta que falta por dentro
_MAX_BLURRY = 0.15  # Fracción de la silueta que quedó translúcida
_MAX_COVERED = 0.12  # Fracción del torso tapada por los brazos
_MIN_THIGH_DROP = 0.35  # Caída vertical del muslo, en longitudes de muslo, para estar de pie


def _cutout_is_poor(alpha: np.ndarray) -> bool:
    solid = alpha > 0.35
    radius = max(2, int(0.008 * max(alpha.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    closed = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    holes = 1.0 - solid.sum() / max(1, ndimage.binary_fill_holes(closed).sum())
    blurry = np.sum((alpha > 0.1) & (alpha < 0.9)) / max(1, np.sum(alpha > 0.1))
    return bool(holes > _MAX_HOLES or blurry > _MAX_BLURRY)


def _looks_seated(layout: CharacterLayout) -> bool:
    sides = ((layout.hip_l, layout.kn_l), (layout.hip_r, layout.kn_r))
    return layout.is_full_body and all(
        (knee[1] - hip[1]) * layout.meter_per_norm_y
        < _MIN_THIGH_DROP * layout.length_m(hip, knee)
        for hip, knee in sides
    )


def review_views(views: CharacterViews) -> list[str]:
    """Vistas que faltan en una hoja: la parte que no se ve se inventa."""
    if views.count == 1:
        return []
    notes = []
    if views.back is None:
        notes.append("No reconozco la vista de espaldas: la espalda será inventada.")
    if not views.sides:
        notes.append("No reconozco ningún perfil: el grosor del cuerpo será aproximado.")
    return notes


def review_import(
    alpha: np.ndarray, layout: CharacterLayout, parts: BodyParts
) -> tuple[str, ...]:
    """Lista de problemas detectados en la imagen, en lenguaje para quien la importa."""
    notes: list[str] = []
    if _cutout_is_poor(alpha):
        notes.append("El recorte perdió partes del personaje: usa un PNG sin fondo.")
    if not layout.limbs:
        notes.append(
            "No reconozco un cuerpo humano: solo se moverán torso y cabeza. "
            "Puedes marcarlo tú con --edit-points."
        )
        return tuple(notes)

    arms = [
        name
        for limb, name in ((LEFT_ARM_LIMB, "izquierdo"), (RIGHT_ARM_LIMB, "derecho"))
        if limb not in layout.limbs
    ]
    if arms:
        notes.append(f"No veo el brazo {' ni el '.join(arms)}: quedará pegado al cuerpo.")
    covered = int(parts.behind_arms.sum())
    if covered > _MAX_COVERED * max(1, covered + int(np.sum(parts.labels == TORSO))):
        notes.append("Los brazos tapan el torso: al separarlos se verá ropa inventada.")
    if _looks_seated(layout):
        notes.append("El personaje parece sentado: las piernas saldrán deformadas.")
    if not layout.is_full_body:
        notes.append("No se ven las piernas completas: el avatar será de medio cuerpo.")
    return tuple(notes)
