"""Renderer 3D en ModernGL con Linear Blend Skinning en GPU y fondo transparente."""

from __future__ import annotations

import moderngl
import numpy as np

from curituber.core.math3d import (
    look_at_mat4,
    mat4_trs,
    perspective_mat4,
    quat_mul,
    quat_normalize,
)
from curituber.core.types import AvatarPose
from curituber.render.glb_loader import SkinnedAvatarAsset


MAX_JOINTS = 64

_SKIN_VERT_SHADER = f"""
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec4 in_color;
in vec2 in_uv;
in ivec4 in_joints;
in vec4 in_weights;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_joints[{MAX_JOINTS}];

out vec3 v_normal;
out vec4 v_color;
out vec2 v_uv;

void main() {{
    mat4 skin =
        in_weights.x * u_joints[in_joints.x] +
        in_weights.y * u_joints[in_joints.y] +
        in_weights.z * u_joints[in_joints.z] +
        in_weights.w * u_joints[in_joints.w];

    vec4 world_pos = skin * vec4(in_pos, 1.0);
    mat3 normal_mat = mat3(skin);
    v_normal = normalize(normal_mat * in_normal);
    v_color = in_color;
    v_uv = in_uv;
    gl_Position = u_proj * u_view * world_pos;
}}
"""

_SKIN_FRAG_SHADER = """
#version 330 core
uniform vec4 u_base_color;
uniform int u_has_tex;
uniform sampler2D u_tex;

in vec3 v_normal;
in vec4 v_color;
in vec2 v_uv;

out vec4 frag_color;

void main() {
    vec3 n = normalize(v_normal);
    vec3 key_dir = normalize(vec3(0.45, 0.70, 0.65));
    vec3 rim_dir = normalize(vec3(-0.55, 0.35, -0.70));

    float key_diff = max(dot(n, key_dir), 0.0);
    float rim_diff = max(dot(n, rim_dir), 0.0) * 0.35;
    float hemi = 0.5 + 0.5 * n.y;
    vec3 light = vec3(0.32, 0.35, 0.40) * hemi + vec3(0.78, 0.76, 0.74) * key_diff + vec3(0.35, 0.55, 0.85) * rim_diff;

    vec4 albedo = v_color * u_base_color;
    if (u_has_tex == 1) {
        albedo *= texture(u_tex, v_uv);
        light = max(light, vec3(0.74));
    }
    if (albedo.a < 0.05) {
        discard;
    }
    frag_color = vec4(albedo.rgb * min(light, vec3(1.12)), albedo.a);
}
"""


def compute_skin_matrices(
    asset: SkinnedAvatarAsset,
    pose: AvatarPose,
    out_mats: np.ndarray,
    *,
    global_buf: np.ndarray | None = None,
    trans_buf: np.ndarray | None = None,
    scale_buf: np.ndarray | None = None,
) -> None:
    """Actualiza `out_mats` (MAX_JOINTS, 4, 4) en formato column-major para el shader."""
    n_joints = min(len(asset.joint_names), MAX_JOINTS)
    global_mats = (
        global_buf
        if (global_buf is not None and len(global_buf) >= n_joints)
        else np.empty((n_joints, 4, 4), dtype=np.float32)
    )
    trans = trans_buf if trans_buf is not None else np.empty((3,), dtype=np.float32)
    scale = scale_buf if scale_buf is not None else np.empty((3,), dtype=np.float32)

    for j in range(n_joints):
        cname = asset.canonical_names[j]
        np.copyto(trans, asset.rest_translations[j])
        rot = asset.rest_rotations[j]
        np.copyto(scale, asset.rest_scales[j])

        if cname is not None and cname in pose.local_rotations:
            delta_rot = pose.local_rotations[cname]
            rot = quat_normalize(quat_mul(rot, delta_rot))

        if cname == "hips":
            trans += pose.root_translation
        elif cname == "eyeL":
            scale[1] *= max(0.08, 1.0 - 0.88 * pose.blink_left)
        elif cname == "eyeR":
            scale[1] *= max(0.08, 1.0 - 0.88 * pose.blink_right)

        local_m = mat4_trs(translation=trans, quat=rot, scale=scale)
        p_idx = asset.joint_parents[j]
        if p_idx < 0:
            np.copyto(global_mats[j], local_m)
        else:
            np.matmul(global_mats[p_idx], local_m, out=global_mats[j])

    # skin_mat = global_mat @ inverse_bind_matrix, luego transponer a column-major OpenGL
    for j in range(n_joints):
        skin_m = global_mats[j] @ asset.inverse_bind_matrices[j]
        out_mats[j] = skin_m.T

    for j in range(n_joints, MAX_JOINTS):
        out_mats[j] = np.eye(4, dtype=np.float32)


class SkinnedAvatarRenderer:
    """Renderizador 3D ligero de un avatar glTF con skinning en GPU."""

    def __init__(self, ctx: moderngl.Context, asset: SkinnedAvatarAsset) -> None:
        self._ctx = ctx
        self._asset = asset
        self._prog = ctx.program(vertex_shader=_SKIN_VERT_SHADER, fragment_shader=_SKIN_FRAG_SHADER)

        self._vbo_pos = ctx.buffer(np.ascontiguousarray(asset.positions, dtype=np.float32).tobytes())
        self._vbo_nrm = ctx.buffer(np.ascontiguousarray(asset.normals, dtype=np.float32).tobytes())
        self._vbo_col = ctx.buffer(np.ascontiguousarray(asset.colors, dtype=np.float32).tobytes())
        self._vbo_uv = ctx.buffer(np.ascontiguousarray(asset.uvs, dtype=np.float32).tobytes())
        self._vbo_jnt = ctx.buffer(np.ascontiguousarray(asset.joints, dtype=np.int32).tobytes())
        self._vbo_wgt = ctx.buffer(np.ascontiguousarray(asset.weights, dtype=np.float32).tobytes())
        self._ibo = ctx.buffer(np.ascontiguousarray(asset.indices, dtype=np.uint32).tobytes())

        self._vao = ctx.vertex_array(
            self._prog,
            [
                (self._vbo_pos, "3f", "in_pos"),
                (self._vbo_nrm, "3f", "in_normal"),
                (self._vbo_col, "4f", "in_color"),
                (self._vbo_uv, "2f", "in_uv"),
                (self._vbo_jnt, "4i", "in_joints"),
                (self._vbo_wgt, "4f", "in_weights"),
            ],
            index_buffer=self._ibo,
            index_element_size=4,
        )

        self._texture: moderngl.Texture | None = None
        if asset.texture_rgba is not None:
            th, tw = asset.texture_rgba.shape[:2]
            self._texture = ctx.texture((tw, th), 4, asset.texture_rgba.tobytes())
            self._texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._prog["u_has_tex"].value = 1
        else:
            self._prog["u_has_tex"].value = 0

        self._prog["u_base_color"].value = asset.base_color
        self._joint_mats = np.tile(np.eye(4, dtype=np.float32), (MAX_JOINTS, 1, 1))
        self._global_buf = np.empty((MAX_JOINTS, 4, 4), dtype=np.float32)
        self._trans_buf = np.empty((3,), dtype=np.float32)
        self._scale_buf = np.empty((3,), dtype=np.float32)
        self._cam_eye = np.zeros((3,), dtype=np.float32)
        self._cam_target = np.zeros((3,), dtype=np.float32)
        self._cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def render(
        self,
        pose: AvatarPose,
        aspect: float,
        camera_mode: str = "auto",
    ) -> None:
        """Renderiza el avatar con encuadre automático según modo cuerpo completo o torso."""
        # Encuadre suave: cuando solo muestras el torso acercamos un poco la cámara al pecho/cabeza.
        legs = float(pose.lower_body_blend)
        eye_y = 1.24 * (1.0 - legs) + 1.02 * legs
        eye_z = 1.45 * (1.0 - legs) + 2.55 * legs
        target_y = 1.22 * (1.0 - legs) + 0.92 * legs
        if camera_mode == "full":
            eye_y, eye_z, target_y = 1.02, 2.55, 0.92
        elif camera_mode == "upper":
            eye_y, eye_z, target_y = 1.24, 1.45, 1.22

        self._cam_eye[0], self._cam_eye[1], self._cam_eye[2] = 0.0, eye_y, eye_z
        self._cam_target[0], self._cam_target[1], self._cam_target[2] = 0.0, target_y, 0.0
        view = look_at_mat4(self._cam_eye, self._cam_target, self._cam_up)
        proj = perspective_mat4(42.0, aspect, 0.1, 30.0)

        compute_skin_matrices(
            self._asset,
            pose,
            self._joint_mats,
            global_buf=self._global_buf,
            trans_buf=self._trans_buf,
            scale_buf=self._scale_buf,
        )
        self._prog["u_view"].write(np.ascontiguousarray(view.T, dtype=np.float32).tobytes())
        self._prog["u_proj"].write(np.ascontiguousarray(proj.T, dtype=np.float32).tobytes())
        self._prog["u_joints"].write(np.ascontiguousarray(self._joint_mats, dtype=np.float32).tobytes())

        if self._texture is not None:
            self._texture.use(location=0)

        self._ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        if self._texture is not None:
            self._texture.release()
        self._vao.release()
        self._ibo.release()
        self._vbo_pos.release()
        self._vbo_nrm.release()
        self._vbo_col.release()
        self._vbo_uv.release()
        self._vbo_jnt.release()
        self._vbo_wgt.release()
        self._prog.release()
