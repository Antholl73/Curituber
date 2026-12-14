"""Vuelta completa del avatar en pose A, renderizada fuera de pantalla (sin ventana ni cámara).

Para la miniatura del menú: `render_turntable` devuelve N fotogramas RGBA del avatar girando sobre
su eje vertical. La cámara es ortográfica y fija, así que el avatar no cambia de tamaño de un
fotograma a otro, y la luz no gira con él. Todos los fotogramas miden lo mismo: se recortan al
hueco que ocupa el avatar en toda la vuelta.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import numpy as np

from curituber.core.math3d import look_at_mat4, quat_from_axis_angle, quat_identity
from curituber.core.types import AvatarPose
from curituber.render.face_shader import MAX_JOINTS
from curituber.render.glb_loader import SkinnedAvatarAsset, load_glb_avatar
from curituber.retarget.skeleton import CANONICAL_BONES

if TYPE_CHECKING:
    import moderngl

A_POSE_DROP_DEG = 45.0  # Cuánto bajan los brazos desde la pose T
_MARGIN = 0.04  # Aire alrededor del avatar (fracción de su alto)


def a_pose(drop_deg: float = A_POSE_DROP_DEG) -> AvatarPose:
    """Pose A quieta: brazos bajados `drop_deg` desde la pose T, cara neutra, sin respirar."""
    rotations = {name: quat_identity() for name in CANONICAL_BONES}
    axis_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    drop = math.radians(drop_deg)
    # Mismo convenio que los brazos en reposo del retargeter: la izquierda del avatar es +X.
    rotations["leftUpperArm"] = quat_from_axis_angle(axis_z, -drop)
    rotations["rightUpperArm"] = quat_from_axis_angle(axis_z, drop)
    return AvatarPose(
        root_translation=np.zeros(3, dtype=np.float32),
        local_rotations=rotations,
        mouth_open=0.0,
        smile=0.0,
        blink_left=0.0,
        blink_right=0.0,
        gaze_xy=(0.0, 0.0),
        left_hand_openness=1.0,
        right_hand_openness=1.0,
        lower_body_blend=1.0,
    )


def posed_positions(asset: SkinnedAvatarAsset, pose: AvatarPose) -> np.ndarray:
    """Vértices en `pose` calculados en la CPU (mismo skinning que el shader)."""
    from curituber.render.avatar_scene import compute_skin_matrices

    mats = np.empty((MAX_JOINTS, 4, 4), dtype=np.float32)
    compute_skin_matrices(asset, pose, mats)
    skin = mats.transpose(0, 2, 1)  # El shader las quiere traspuestas: se deshace
    homo = np.concatenate([asset.positions, np.ones((len(asset.positions), 1))], axis=1)
    out = np.zeros((len(homo), 4), dtype=np.float32)
    for k in range(4):
        moved = np.einsum("vab,vb->va", skin[asset.joints[:, k]], homo)
        out += asset.weights[:, k, None] * moved
    return out[:, :3]


def turntable_angles(count: int) -> np.ndarray:
    """Ángulos (radianes) de una vuelta completa en `count` pasos iguales, sin repetir 0 y 2π."""
    return np.arange(count, dtype=np.float32) * (2.0 * math.pi / max(1, count))


def spin_matrix(center: np.ndarray, angle: float) -> np.ndarray:
    """Matriz 4×4 que gira `angle` alrededor del eje vertical que pasa por `center`."""
    c, s = math.cos(angle), math.sin(angle)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    cx, cz = float(center[0]), float(center[2])
    m[0, 3] = cx - (c * cx + s * cz)
    m[2, 3] = cz - (-s * cx + c * cz)
    return m


def ortho_mat4(half_w: float, half_h: float, near: float, far: float) -> np.ndarray:
    """Proyección ortográfica OpenGL centrada."""
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1] = 1.0 / half_w, 1.0 / half_h
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def fit_camera(points: np.ndarray, height_px: int) -> tuple[np.ndarray, ...]:
    """Cámara de frente que encuadra la vuelta entera: (vista, proyección, eje, ancho, alto)."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) * 0.5
    radius = float(np.hypot(points[:, 0] - center[0], points[:, 2] - center[2]).max())
    pad = (hi[1] - lo[1]) * _MARGIN
    half_h = float(hi[1] - lo[1]) * 0.5 + pad
    half_w = max(radius + pad, 1e-3)
    eye = np.array([center[0], center[1], center[2] + radius + 1.0], dtype=np.float32)
    view = look_at_mat4(eye, center.astype(np.float32), np.array([0.0, 1.0, 0.0], np.float32))
    proj = ortho_mat4(half_w, half_h, 0.01, 2.0 * radius + 2.0)
    width_px = max(8, round(height_px * half_w / half_h))
    return view, proj, center, np.array([width_px, height_px])


def crop_to_content(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Recorta todos los fotogramas al recuadro que ocupa el avatar en alguno de ellos."""
    seen = np.zeros(frames[0].shape[:2], dtype=bool)
    for frame in frames:
        seen |= frame[..., 3] > 0
    if not seen.any():
        raise ValueError("El avatar no aparece en ningún fotograma de la vuelta")
    rows, cols = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return [np.ascontiguousarray(f[y0:y1, x0:x1]) for f in frames]


def _headless_context() -> moderngl.Context:
    """Contexto OpenGL sin ventana: EGL en Linux (sin servidor gráfico) o el de serie."""
    import moderngl

    if sys.platform.startswith("linux"):
        # EGL funciona sin servidor gráfico; si el driver no lo ofrece, se usa el backend normal.
        with contextlib.suppress(Exception):
            return moderngl.create_standalone_context(backend="egl")
    return moderngl.create_standalone_context()


def render_turntable(
    glb_path: Path, *, frames: int = 36, height: int = 360, supersample: int = 2
) -> list[np.ndarray]:
    """`frames` fotogramas RGBA (alto ≤ `height`) del avatar en pose A dando una vuelta."""
    from PIL import Image

    from curituber.render.avatar_scene import SkinnedAvatarRenderer

    asset = load_glb_avatar(glb_path)
    pose = a_pose()
    view, proj, center, size = fit_camera(posed_positions(asset, pose), height * supersample)
    w, h = int(size[0]), int(size[1])
    ctx = _headless_context()
    try:
        renderer = SkinnedAvatarRenderer(ctx, asset)
        fbo = ctx.framebuffer(
            color_attachments=[ctx.renderbuffer((w, h), 4)],
            depth_attachment=ctx.depth_renderbuffer((w, h)),
        )
        fbo.use()
        shots: list[np.ndarray] = []
        for angle in turntable_angles(frames):
            fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            renderer.render_view(pose, view, proj, model=spin_matrix(center, float(angle)))
            raw = np.frombuffer(fbo.read(components=4, alignment=1), dtype=np.uint8)
            shots.append(raw.reshape(h, w, 4)[::-1].copy())  # OpenGL empieza por abajo
        renderer.release()
        fbo.release()
    finally:
        ctx.release()
    out: list[np.ndarray] = []
    for shot in crop_to_content(shots):  # Suavizar bordes: se renderiza grande y se reduce
        img = Image.fromarray(shot, "RGBA")
        small = (max(1, img.width // supersample), max(1, img.height // supersample))
        out.append(np.asarray(img.resize(small, Image.Resampling.LANCZOS), dtype=np.uint8))
    return out
