"""Mapa de la cara "posición en reposo → UV" para deformar la textura sin romperla.

Para cerrar un párpado o mover un labio se lee la textura desde otro punto de la cara. Calcularlo
con la derivada de cada triángulo rompe la imagen en trozos donde la malla tiene relieve (la UV no
cambia igual en todos los triángulos). Aquí se rasteriza una sola vez, al cargar el avatar, la UV
de la cara vista de frente en una textura de coma flotante: el shader pregunta "¿qué UV hay en este
punto de la cara?" y la respuesta es continua. El canal `b` vale 1 donde hay cara y 0 fuera.
"""

from __future__ import annotations

import moderngl
import numpy as np

from curituber.render.glb_loader import FaceRigMeta

_MAP_PX = 512  # Lado mayor del mapa: ~0,5 mm por texel en una cara normal

_BAKE_VERT = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
uniform vec4 u_region;  // x0, y0, ancho, alto en metros
uniform vec2 u_zrange;
out vec2 v_uv;
out float v_nz;
void main() {
    vec2 p = (in_pos.xy - u_region.xy) / u_region.zw * 2.0 - 1.0;
    // Lo de delante (z mayor) gana: es lo que se ve de frente.
    float d = 1.0 - 2.0 * (in_pos.z - u_zrange.x) / max(1e-6, u_zrange.y - u_zrange.x);
    gl_Position = vec4(p, clamp(d, -1.0, 1.0), 1.0);
    v_uv = in_uv;
    v_nz = in_normal.z;
}
"""

_BAKE_FRAG = """
#version 330 core
in vec2 v_uv;
in float v_nz;
out vec4 out_uv;
void main() {
    if (v_nz < 0.25) {
        discard;  // Solo la cara que mira al frente, igual que la animación del shader
    }
    out_uv = vec4(v_uv, 1.0, 1.0);
}
"""


def face_map_region(face: FaceRigMeta) -> tuple[float, float, float, float] | None:
    """Rectángulo (x0, y0, ancho, alto) en metros que cubre ojos, párpados, boca y mentón."""
    boxes = [b for b in (face.eye_left_box, face.eye_right_box) if b is not None]
    rects = [
        (cx - 1.6 * rx, cy - 2.0 * ry, cx + 1.6 * rx, cy + 4.5 * ry) for cx, cy, rx, ry in boxes
    ]
    if face.has_mouth and face.mouth_box is not None:
        cx, cy, rx, ry = face.mouth_box
        rects.append(
            (cx - 3.1 * rx, min(face.chin_y, cy - 5.2 * ry) - 0.01, cx + 3.1 * rx, cy + 3.2 * ry)
        )
    if not rects:
        return None
    arr = np.array(rects, dtype=np.float64)
    x0, y0 = arr[:, 0].min(), arr[:, 1].min()
    x1, y1 = arr[:, 2].max(), arr[:, 3].max()
    if x1 - x0 < 1e-4 or y1 - y0 < 1e-4:
        return None
    return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def bake_face_uv_map(
    ctx: moderngl.Context,
    buffers: tuple[moderngl.Buffer, moderngl.Buffer, moderngl.Buffer, moderngl.Buffer],
    positions: np.ndarray,
    region: tuple[float, float, float, float],
) -> moderngl.Texture:
    """Rasteriza la UV de la cara (vbo de posición, normal, UV e índices) dentro de `region`."""
    vbo_pos, vbo_nrm, vbo_uv, ibo = buffers
    _, _, rw, rh = region
    scale = _MAP_PX / max(rw, rh)
    size = (max(16, round(rw * scale)), max(16, round(rh * scale)))

    prog = ctx.program(vertex_shader=_BAKE_VERT, fragment_shader=_BAKE_FRAG)
    prog["u_region"].value = region
    prog["u_zrange"].value = (float(positions[:, 2].min()), float(positions[:, 2].max()))
    vao = ctx.vertex_array(
        prog,
        [(vbo_pos, "3f", "in_pos"), (vbo_nrm, "3f", "in_normal"), (vbo_uv, "2f", "in_uv")],
        index_buffer=ibo,
        index_element_size=4,
    )
    tex = ctx.texture(size, 4, dtype="f4")
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = tex.repeat_y = False
    depth = ctx.depth_renderbuffer(size)
    fbo = ctx.framebuffer(color_attachments=[tex], depth_attachment=depth)

    previous = ctx.fbo
    fbo.use()
    fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
    ctx.disable(moderngl.CULL_FACE)
    ctx.enable(moderngl.DEPTH_TEST)
    vao.render(moderngl.TRIANGLES)
    restore = previous if previous is not None else ctx.screen
    if restore is not None and not isinstance(restore.mglo, moderngl.InvalidObject):
        restore.use()  # Se sigue dibujando donde se dibujaba antes

    for obj in (fbo, depth, vao, prog):
        obj.release()
    return tex
