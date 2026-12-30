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
from curituber.render.face_shader import MAX_JOINTS, SKIN_FRAG_SHADER, SKIN_VERT_SHADER
from curituber.render.face_uv_map import bake_face_uv_map, face_map_region
from curituber.render.glb_loader import SkinnedAvatarAsset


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

    face_rig = asset.face_rig
    for j in range(n_joints):
        cname = asset.canonical_names[j]
        np.copyto(trans, asset.rest_translations[j])
        rot = asset.rest_rotations[j]
        np.copyto(scale, asset.rest_scales[j])

        if cname is not None and cname in pose.local_rotations:
            skip_face = cname == "jaw" and not face_rig.has_mouth
            if not skip_face:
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
        self._asset: SkinnedAvatarAsset | None = asset
        self._prog = ctx.program(vertex_shader=SKIN_VERT_SHADER, fragment_shader=SKIN_FRAG_SHADER)

        self._vbo_pos = ctx.buffer(
            np.ascontiguousarray(asset.positions, dtype=np.float32).tobytes()
        )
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
        self._uv_map: moderngl.Texture | None = None
        region = face_map_region(asset.face_rig) if self._texture is not None else None
        if region is not None:
            buffers = (self._vbo_pos, self._vbo_nrm, self._vbo_uv, self._ibo)
            self._uv_map = bake_face_uv_map(ctx, buffers, asset.positions, region)
        self._set_uniform("u_tex", 0)
        self._set_uniform("u_rest_uv", 1)
        self._set_uniform("u_uv_region", region or (0.0, 0.0, 0.0, 0.0))
        self._upload_face_rig_static()
        self._joint_mats = np.tile(np.eye(4, dtype=np.float32), (MAX_JOINTS, 1, 1))
        self._global_buf = np.empty((MAX_JOINTS, 4, 4), dtype=np.float32)
        self._trans_buf = np.empty((3,), dtype=np.float32)
        self._scale_buf = np.empty((3,), dtype=np.float32)
        self._cam_eye = np.zeros((3,), dtype=np.float32)
        self._cam_target = np.zeros((3,), dtype=np.float32)
        self._cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def _set_uniform(self, name: str, value: object) -> None:
        if name in self._prog:
            self._prog[name].value = value

    def _upload_face_rig_static(self) -> None:
        if self._asset is None:
            return
        fr = self._asset.face_rig
        zero4 = (0.0, 0.0, 0.0, 0.0)
        self._set_uniform("u_mouth", fr.mouth_box if (fr.has_mouth and fr.mouth_box) else zero4)
        self._set_uniform("u_chin_y", float(fr.chin_y))
        self._set_uniform("u_cavity_rgb", fr.cavity_rgb)
        self._set_uniform("u_eye_l", fr.eye_left_box or zero4)
        self._set_uniform("u_eye_r", fr.eye_right_box or zero4)

    def _upload_face_pose(self, pose: AvatarPose) -> None:
        if self._asset is None:
            return
        fr = self._asset.face_rig
        self._set_uniform(
            "u_mouth_open", float(np.clip(pose.mouth_open, 0.0, 1.0)) if fr.has_mouth else 0.0
        )
        self._set_uniform("u_smile", float(np.clip(pose.smile, 0.0, 1.0)) if fr.has_mouth else 0.0)
        ms = pose.mouth_shape
        self._set_uniform("u_smile_tilt", float(ms.smile_tilt) if fr.has_mouth else 0.0)
        self._set_uniform(
            "u_mouth_shape",
            (float(ms.pucker), float(ms.stretch), float(ms.frown), float(ms.side))
            if fr.has_mouth
            else (0.0, 0.0, 0.0, 0.0),
        )
        # Un ojo apenas entornado (mirar abajo, sonreír) no mueve el párpado: así no tiembla.
        lids = np.clip((np.array((pose.blink_left, pose.blink_right)) - 0.12) / 0.73, 0.0, 1.0)
        self._set_uniform(
            "u_blink", (float(lids[0]), float(lids[1])) if fr.has_eyes else (0.0, 0.0)
        )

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
        elif camera_mode == "stream":
            # Plano streamer: del abdomen/cintura para arriba con margen limpio sobre la cabeza.
            eye_y, eye_z, target_y = 1.40, 1.06, 1.38

        self._cam_eye[0], self._cam_eye[1], self._cam_eye[2] = 0.0, eye_y, eye_z
        self._cam_target[0], self._cam_target[1], self._cam_target[2] = 0.0, target_y, 0.0
        view = look_at_mat4(self._cam_eye, self._cam_target, self._cam_up)
        proj = perspective_mat4(42.0, aspect, 0.1, 30.0)
        self.render_view(pose, view, proj)

    def render_view(
        self,
        pose: AvatarPose,
        view: np.ndarray,
        proj: np.ndarray,
        model: np.ndarray | None = None,
    ) -> None:
        """Renderiza con cámara propia; `model` (4×4) gira o mueve el avatar entero (luz fija)."""
        if self._asset is None:
            return
        compute_skin_matrices(
            self._asset,
            pose,
            self._joint_mats,
            global_buf=self._global_buf,
            trans_buf=self._trans_buf,
            scale_buf=self._scale_buf,
        )
        if model is not None:  # Matrices traspuestas (column-major): (M·S)ᵀ = Sᵀ·Mᵀ
            np.matmul(self._joint_mats, model.T.astype(np.float32), out=self._joint_mats)
        self._prog["u_view"].write(np.ascontiguousarray(view.T, dtype=np.float32).tobytes())
        self._prog["u_proj"].write(np.ascontiguousarray(proj.T, dtype=np.float32).tobytes())
        self._prog["u_joints"].write(
            np.ascontiguousarray(self._joint_mats, dtype=np.float32).tobytes()
        )
        self._upload_face_pose(pose)

        if self._texture is not None:
            self._texture.use(location=0)
        if self._uv_map is not None:
            self._uv_map.use(location=1)

        self._ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        if self._asset is None:
            return
        if self._texture is not None:
            self._texture.release()
            self._texture = None
        if self._uv_map is not None:
            self._uv_map.release()
            self._uv_map = None
        self._vao.release()
        self._ibo.release()
        self._vbo_pos.release()
        self._vbo_nrm.release()
        self._vbo_col.release()
        self._vbo_uv.release()
        self._vbo_jnt.release()
        self._vbo_wgt.release()
        self._prog.release()
        self._asset = None
