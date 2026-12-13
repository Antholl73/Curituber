"""Renderizador fullscreen de un frame RGB sobre ModernGL."""

from __future__ import annotations

import moderngl
import numpy as np

_VERT_SHADER = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = vec2(in_uv.x, 1.0 - in_uv.y);
}
"""

_FRAG_SHADER = """
#version 330 core
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 frag_color;
void main() {
    frag_color = texture(u_tex, v_uv);
}
"""


class TexturedQuadRenderer:
    """Dibuja una imagen RGB en pantalla completa usando una sola textura reutilizable."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int) -> None:
        self._ctx = ctx
        self._prog = ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)
        vertices = np.array(
            [
                -1.0,
                -1.0,
                0.0,
                0.0,
                1.0,
                -1.0,
                1.0,
                0.0,
                -1.0,
                1.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
            dtype="f4",
        )
        self._vbo = ctx.buffer(vertices.tobytes())
        self._vao = ctx.vertex_array(self._prog, [(self._vbo, "2f 2f", "in_pos", "in_uv")])
        self._texture = ctx.texture((width, height), 3)
        self._texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._tex_size = (width, height)

    def draw_rgb(self, rgb_frame: np.ndarray) -> None:
        h, w = rgb_frame.shape[:2]
        if (w, h) != self._tex_size:
            self._texture.release()
            self._texture = self._ctx.texture((w, h), 3)
            self._texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._tex_size = (w, h)

        self._ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._texture.write(memoryview(np.ascontiguousarray(rgb_frame)))
        self._texture.use(location=0)
        self._vao.render(moderngl.TRIANGLE_STRIP)

    def release(self) -> None:
        self._texture.release()
        self._vbo.release()
        self._vao.release()
        self._prog.release()
