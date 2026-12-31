"""Capa del avatar: se dibuja una vez por frame y se reparte a la ventana y a la cámara virtual.

Con la cámara virtual activa, antes el avatar se dibujaba dos veces por frame (ventana + cámara).
Ahora se dibuja una vez en una textura con fondo transparente y se copia a cada salida sobre su
fondo. La copia es exacta píxel a píxel cuando el destino mide lo mismo que la capa (el caso de
serie, 960×720), y la ventana muestra justo lo que reciben OBS, Discord o Meet.
"""

from __future__ import annotations

import moderngl
import numpy as np

_VERT_SHADER = """
#version 330 core
in vec2 in_pos;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

# Píxel cubierto = alfa > 0: el avatar escribe su color tal cual (alfa ≥ 0.05, sin mezclar) y la
# capa se limpia a (0, 0, 0, 0). Con escala 1:1 solo pesa el texel propio (copia exacta); al
# escalar se interpola entre los 4 vecinos solo con los cubiertos, para no oscurecer el borde. Los
# píxeles sin avatar no se tocan: el destino se borra antes con su fondo (mismo redondeo que el
# dibujo directo).
_FRAG_SHADER = """
#version 330 core
uniform sampler2D u_layer;
uniform vec4 u_bg;
uniform vec2 u_origin;   // Esquina inferior izquierda del destino (píxeles)
uniform vec2 u_scale;    // Píxeles de la capa por cada píxel del destino
uniform float u_flip;    // 1: filas de arriba abajo (lectura directa para la cámara virtual)
uniform float u_dst_h;   // Alto del destino (para el volteo)
out vec4 frag_color;

vec4 tap(ivec2 p, ivec2 size, out float covered) {
    vec4 t = texelFetch(u_layer, clamp(p, ivec2(0), size - 1), 0);
    covered = t.a > 0.0 ? 1.0 : 0.0;
    return t;
}

void main() {
    ivec2 size = textureSize(u_layer, 0);
    vec2 d = gl_FragCoord.xy - u_origin;
    if (u_flip > 0.5) {
        d.y = u_dst_h - d.y;
    }
    if (u_scale == vec2(1.0)) {
        // Copia 1:1 (caso de serie): un texel por píxel, sin interpolar
        vec4 own = texelFetch(u_layer, ivec2(d), 0);
        if (own.a <= 0.0) {
            discard;
        }
        frag_color = own;
        return;
    }
    vec2 st = d * u_scale - 0.5;
    vec2 base = floor(st);
    vec2 f = st - base;
    ivec2 i0 = ivec2(base);
    float c00, c10, c01, c11;
    vec4 t00 = tap(i0, size, c00);
    vec4 t10 = tap(i0 + ivec2(1, 0), size, c10);
    vec4 t01 = tap(i0 + ivec2(0, 1), size, c01);
    vec4 t11 = tap(i0 + ivec2(1, 1), size, c11);
    float w00 = (1.0 - f.x) * (1.0 - f.y) * c00;
    float w10 = f.x * (1.0 - f.y) * c10;
    float w01 = (1.0 - f.x) * f.y * c01;
    float w11 = f.x * f.y * c11;
    float cover = w00 + w10 + w01 + w11;
    if (cover <= 0.0) {
        discard;  // El fondo lo pone el borrado previo del destino, como al dibujar directo
    }
    vec4 avatar = (t00 * w00 + t10 * w10 + t01 * w01 + t11 * w11) / cover;
    frag_color = mix(u_bg, avatar, cover);
}
"""


def fit_viewport(dst_w: int, dst_h: int, src_w: int, src_h: int) -> tuple[int, int, int, int]:
    """Rectángulo `(x, y, ancho, alto)` más grande con la proporción de la capa, centrado."""
    scale = min(dst_w / max(1, src_w), dst_h / max(1, src_h))
    w = max(1, min(dst_w, round(src_w * scale)))
    h = max(1, min(dst_h, round(src_h * scale)))
    return (dst_w - w) // 2, (dst_h - h) // 2, w, h


class AvatarLayer:
    """Textura RGBA (con profundidad) donde se dibuja el avatar una vez por frame."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int) -> None:
        self.width = max(16, int(width))
        self.height = max(16, int(height))
        self._ctx = ctx
        self._color = ctx.texture((self.width, self.height), 4)
        self._color.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._depth = ctx.depth_renderbuffer((self.width, self.height))
        self._fbo = ctx.framebuffer(color_attachments=[self._color], depth_attachment=self._depth)
        self._prog = ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
        self._vbo = ctx.buffer(quad.tobytes())
        self._vao = ctx.vertex_array(self._prog, [(self._vbo, "2f", "in_pos")])
        self._prog["u_layer"].value = 0  # type: ignore[union-attr]

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def begin(self) -> None:
        """Activa la capa y la deja transparente: a continuación se dibuja el avatar."""
        self._fbo.use()
        self._ctx.viewport = (0, 0, self.width, self.height)
        self._fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

    def composite(
        self,
        viewport: tuple[int, int, int, int],
        bg_rgba: tuple[float, float, float, float],
        *,
        flip: bool = False,
    ) -> None:
        """Copia la capa en el `viewport` del framebuffer activo, ya borrado con `bg_rgba`.

        `bg_rgba` solo se usa para suavizar el borde del avatar cuando la copia se escala.
        """
        x, y, w, h = viewport
        self._ctx.viewport = viewport
        self._ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._prog["u_bg"].value = tuple(float(c) for c in bg_rgba)  # type: ignore[union-attr]
        self._prog["u_origin"].value = (float(x), float(y))  # type: ignore[union-attr]
        self._prog["u_scale"].value = (self.width / w, self.height / h)  # type: ignore[union-attr]
        self._prog["u_flip"].value = 1.0 if flip else 0.0  # type: ignore[union-attr]
        self._prog["u_dst_h"].value = float(h)  # type: ignore[union-attr]
        self._color.use(location=0)
        self._vao.render(moderngl.TRIANGLE_STRIP)

    def release(self) -> None:
        self._vao.release()
        self._vbo.release()
        self._prog.release()
        self._fbo.release()
        self._depth.release()
        self._color.release()
