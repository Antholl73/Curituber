"""Prompts listos para copiar y pegar en IAs de imagen para generar hojas compatibles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    """Plantilla de prompt optimizada para el importador One-Shot de Curituber."""

    key: str
    title: str
    summary: str
    text: str


AI_SHEET_PROMPTS: tuple[PromptTemplate, ...] = (
    PromptTemplate(
        key="sheet_en",
        title="Hoja 4 vistas · Posición anatómica — Inglés (Recomendado Nano Banana 3)",
        summary="Evita 'A-pose' y usa posición anatómica supinada (pulgares afuera, palmas a cámara).",
        text=(
            "Using the attached image as strict reference for the character's exact face, hair, "
            "outfit, colors, and proportions, draw an orthographic full-body character reference "
            "sheet with 4 evenly spaced standing figures in one single horizontal row, ordered from "
            "left to right: front view, left side profile, back view, right side profile. "
            "Every figure stands upright in the standard medical anatomical position with straight "
            "arms angled 30 degrees away from the hips and legs slightly apart, feet flat on the "
            "same horizontal ground line and identical height and scale across all four views. "
            "Hand pose is critical: forearms are fully supinated (rotated outward) so that in the "
            "front view the flat inner palm surface and palm lines of both open hands face straight "
            "at the camera, with all five fingers spread wide apart, thumbs on the outer edge "
            "farthest from the body, and pinky fingers closest to the thighs. "
            "In the back view, the backs of both open hands face straight at the camera with "
            "thumbs on the outer edges. "
            "Clean flat even lighting, solid pure white background (#FFFFFF), empty hands, "
            "clean unobstructed silhouette."
        ),
    ),
    PromptTemplate(
        key="sheet_es",
        title="Hoja 4 vistas · Posición anatómica — Español",
        summary="Misma posición anatómica en español (antebrazos rotados hacia afuera, palmas al frente).",
        text=(
            "Usando la imagen adjunta como referencia fiel del rostro, cabello, ropa, colores y "
            "proporciones exactas del personaje, genera una lámina de referencia ortográfica de "
            "cuerpo entero con 4 figuras de pie bien separadas en una sola fila horizontal, en este "
            "orden de izquierda a derecha: frente, perfil izquierdo, espalda y perfil derecho. "
            "Las cuatro figuras tienen exactamente la misma altura, escala y línea de suelo, de pie "
            "en posición anatómica médica estándar con los brazos rectos separados 30 grados de las "
            "caderas y las piernas ligeramente abiertas con pies planos. "
            "Detalle clave en las manos: los antebrazos están completamente rotados hacia afuera "
            "(supinados) de modo que en la vista frontal se ve toda la cara interna plana de ambas "
            "palmas mirando directo a la cámara, con los cinco dedos abiertos y separados, los "
            "pulgares en el borde exterior más alejado del cuerpo y los meñiques más cerca de los "
            "muslos. En la vista de espaldas se ve el dorso plano de ambas manos abiertas con los "
            "pulgares hacia afuera. "
            "Iluminación plana uniforme, fondo blanco puro liso (#FFFFFF), manos vacías y silueta limpia."
        ),
    ),
    PromptTemplate(
        key="fix_hands_en",
        title="Corregir SOLO las manos de una hoja ya hecha — Inglés (Paso 2 Nano Banana)",
        summary="Adjunta tu hoja ya generada para girar solo las palmas hacia la cámara sin cambiar el resto.",
        text=(
            "Edit ONLY the forearms and hands of the front view and back view in this character "
            "sheet, keeping the face, hair, clothing, body proportions, side profiles, alignment, "
            "and pure white background completely identical. "
            "Rotate both forearms outward into standard anatomical position so that in the front "
            "view the full flat inner palms of both open hands face directly toward the viewer with "
            "all five fingers clearly visible and spread apart, thumbs pointing outward away from "
            "the body and pinkies closest to the thighs. "
            "In the back view, show the flat backs of both open hands facing the viewer with "
            "all five spread fingers visible and thumbs on the outer edges."
        ),
    ),
    PromptTemplate(
        key="upper_en",
        title="Solo torso frontal · Posición anatómica — Inglés",
        summary="Para avatares de medio cuerpo (stream sentado) con palmas abiertas al frente.",
        text=(
            "Using the attached image as strict reference for the character's exact face, hair, "
            "outfit, and colors, draw a clean orthographic front-view upper-body portrait from hips "
            "to top of head in the standard anatomical standing position. Arms straight and angled "
            "30 degrees away from the torso, forearms rotated outward (supinated) so the flat inner "
            "palms of both open hands face directly toward the camera with all five fingers spread "
            "wide apart, thumbs on the outer edges farthest from the body and pinkies closest to "
            "the hips. Clear neck and chin silhouette, empty hands, flat even studio lighting, "
            "solid pure white background (#FFFFFF)."
        ),
    ),
)
