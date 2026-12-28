"""Compositor ModernGL offscreen: renderiza avatares 3D RGBA y los mezcla sobre el video."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import moderngl
import numpy as np

from curituber.core.math3d import quat_from_euler_xyz_deg, quat_identity, quat_slerp
from curituber.core.types import AvatarPose, CalibrationState
from curituber.render.avatar_scene import SkinnedAvatarRenderer
from curituber.render.glb_loader import SkinnedAvatarAsset, load_glb_avatar
from curituber.retarget.skeleton import DEFAULT_REST_DIRS, extract_finger_rest_dirs
from curituber.retarget.solver import HumanoidRetargeter, RetargetConfig
from curituber.video.align import (
    AvatarMetrics,
    compute_shot_model_matrices,
    make_video_camera,
    measure_avatar_metrics,
)
from curituber.video.contracts import (
    CharacterTrack,
    Shot,
    SwapMode,
    TargetSpec,
    VideoMeta,
    VideoSwapConfig,
)
from curituber.video.io import FfmpegVideoWriter, FramePrefetcher
from curituber.video.lighting import (
    TemporalTintSmoother,
    composite_avatar_rgba,  # noqa: F401 - reexportado (pruebas y código externo)
    composite_avatar_rgba_inplace,
)
from curituber.video.pose_adapter import compute_shot_yaw_series, track_frame_to_tracking_frame

_HEAD_BONES = frozenset({"head", "jaw", "eyeL", "eyeR"})
_NECK_BONES = frozenset({"neck"})


def _create_standalone_context() -> moderngl.Context:
    """Crea un contexto OpenGL sin ventana (EGL en Linux, por defecto en Windows/macOS)."""
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            return moderngl.create_standalone_context(backend="egl")
    return moderngl.create_standalone_context()


def _head_only_asset(asset: SkinnedAvatarAsset, metrics: AvatarMetrics) -> SkinnedAvatarAsset:
    """Devuelve una copia del avatar conservando solo la cabeza (con mandíbula y pelo limpios)."""
    head_joint_ids = [
        idx for idx, cname in enumerate(asset.canonical_names) if cname in _HEAD_BONES
    ]
    neck_joint_ids = [
        idx for idx, cname in enumerate(asset.canonical_names) if cname in _NECK_BONES
    ]
    if not head_joint_ids:
        keep_vert = asset.positions[:, 1] >= (metrics.shoulders_y + 0.05)
    else:
        head_weight = np.zeros((asset.positions.shape[0],), dtype=np.float32)
        neck_weight = np.zeros((asset.positions.shape[0],), dtype=np.float32)
        for slot in range(asset.joints.shape[1]):
            in_head = np.isin(asset.joints[:, slot], head_joint_ids)
            head_weight += np.where(in_head, asset.weights[:, slot], 0.0)
            if neck_joint_ids:
                in_neck = np.isin(asset.joints[:, slot], neck_joint_ids)
                neck_weight += np.where(in_neck, asset.weights[:, slot], 0.0)
        neck_span = max(0.05, metrics.head_y - metrics.shoulders_y)
        neck_cut_y = min(
            metrics.head_y - 0.14 * metrics.head_height,
            metrics.shoulders_y + 0.45 * neck_span,
        )
        chin_cut_y = metrics.head_y - 0.06 * metrics.head_height
        keep_vert = (
            ((head_weight >= 0.45) & (asset.positions[:, 1] >= neck_cut_y))
            | (((head_weight + neck_weight) >= 0.85) & (asset.positions[:, 1] >= chin_cut_y))
        )

    tris = asset.indices.reshape(-1, 3)
    keep_tri = keep_vert[tris[:, 0]] & keep_vert[tris[:, 1]] & keep_vert[tris[:, 2]]
    if not np.any(keep_tri):
        return asset
    return replace(asset, indices=tris[keep_tri].reshape(-1).astype(np.uint32))


class _RgbaOffscreenBuffer:
    """FBO offscreen RGBA con buffers pre-asignados (0 asignaciones por frame)."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int) -> None:
        self.width = max(16, int(width))
        self.height = max(16, int(height))
        self._ctx = ctx
        self.fbo = ctx.simple_framebuffer((self.width, self.height), components=4)
        self._raw = bytearray(self.width * self.height * 4)
        self._raw_view = np.frombuffer(self._raw, dtype=np.uint8).reshape(
            (self.height, self.width, 4)
        )
        self._rgba_out = np.empty((self.height, self.width, 4), dtype=np.uint8)

    def clear_transparent(self) -> None:
        self.fbo.use()
        self._ctx.viewport = (0, 0, self.width, self.height)
        self._ctx.clear(0.0, 0.0, 0.0, 0.0)

    def read_rgba(self) -> np.ndarray:
        self.fbo.read_into(self._raw, components=4, alignment=1)
        np.copyto(self._rgba_out, self._raw_view[::-1])
        return self._rgba_out

    def release(self) -> None:
        self.fbo.release()


@dataclass
class _LoadedAvatar:
    renderer: SkinnedAvatarRenderer
    metrics: AvatarMetrics
    rest_dirs: dict[str, np.ndarray]


def _isolate_head_pose(pose: AvatarPose, head_euler_deg: np.ndarray, body_yaw_deg: float) -> None:
    """En modo `head`, mantiene el tronco quieto para que la cabeza pivote sobre su propio centro."""
    for bone in ("hips", "spine", "chest"):
        if bone in pose.local_rotations:
            pose.local_rotations[bone] = quat_identity()
    pitch = float(np.clip(head_euler_deg[0], -40.0, 40.0))
    has_head_yaw = abs(float(head_euler_deg[1])) > 1e-3 and abs(float(body_yaw_deg)) < 78.0
    yaw = float(
        np.clip(head_euler_deg[1], -75.0, 75.0)
        if has_head_yaw
        else np.clip(-float(body_yaw_deg), -180.0, 180.0)
    )
    roll = float(np.clip(head_euler_deg[2], -35.0, 35.0))
    q_head = quat_from_euler_xyz_deg(pitch, yaw, roll)
    pose.local_rotations["neck"] = quat_slerp(quat_identity(), q_head, 0.15)
    pose.local_rotations["head"] = quat_slerp(quat_identity(), q_head, 0.85)


def _load_avatar_slot(
    ctx: moderngl.Context,
    glb_path: Path,
    mode: SwapMode,
) -> _LoadedAvatar:
    asset = load_glb_avatar(glb_path)
    metrics = measure_avatar_metrics(asset)
    if mode == "head":
        asset = _head_only_asset(asset, metrics)
    rest_dirs = {
        **DEFAULT_REST_DIRS,
        **extract_finger_rest_dirs(asset.canonical_names, asset.rest_translations),
    }
    return _LoadedAvatar(
        renderer=SkinnedAvatarRenderer(ctx, asset),
        metrics=metrics,
        rest_dirs=rest_dirs,
    )


OcclusionEntry = tuple[np.ndarray, np.ndarray]


def render_video_swap(
    meta: VideoMeta,
    shots: list[Shot],
    targets_by_shot: dict[int, list[TargetSpec]],
    tracks_by_key: dict[tuple[int, int], CharacterTrack],
    output_path: Path,
    config: VideoSwapConfig,
    *,
    clean_bg_by_shot: dict[int, Path] | None = None,
    occlusions_by_key: dict[tuple[int, int], OcclusionEntry] | None = None,
    occlusion_loader: Callable[[int, int], OcclusionEntry | None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Renderiza todos los planos del video con ModernGL offscreen y exporta el MP4 final.

    - `occlusion_loader(shot, target)` carga las oclusiones plano a plano (solo las del plano
      actual están en RAM); `occlusions_by_key` sigue aceptando un diccionario ya cargado.
    - Si `on_progress` lanza una excepción (p. ej. cancelación), el MP4 a medias se borra.
    - Cada plano escribe exactamente `shot.frame_count` frames (si el fondo limpio trae menos,
      se repite el último) para que el audio no se desincronice.
    """
    ctx = _create_standalone_context()
    fbo = _RgbaOffscreenBuffer(ctx, meta.width, meta.height)
    fbo.fbo.use()
    view, proj, vis_w, vis_h = make_video_camera(meta.width, meta.height)
    aspect = float(meta.width) / max(1.0, float(meta.height))
    calibration = CalibrationState()

    avatar_cache: dict[tuple[Path, SwapMode], _LoadedAvatar] = {}
    out_buf = np.empty((meta.height, meta.width, 3), dtype=np.uint8)
    total_target_frames = sum(s.frame_count for s in shots)
    rendered = 0
    preloaded_occ = occlusions_by_key or {}

    def _tick() -> None:
        nonlocal rendered
        rendered += 1
        if on_progress is not None and (rendered % 15 == 0 or rendered == total_target_frames):
            on_progress(rendered, total_target_frames)

    try:
        # Precargar avatares únicos una sola vez por sesión de render.
        for shot_targets in targets_by_shot.values():
            for tgt in shot_targets:
                key = (tgt.avatar_glb.resolve(), tgt.mode)
                if key not in avatar_cache:
                    avatar_cache[key] = _load_avatar_slot(ctx, tgt.avatar_glb, tgt.mode)

        audio_src = meta.path if meta.has_audio else None
        with FfmpegVideoWriter(
            output_path,
            meta.width,
            meta.height,
            meta.fps,
            audio_source=audio_src,
            crf=config.crf,
        ) as writer:
            for shot in shots:
                shot_targets = targets_by_shot.get(shot.index, [])
                video_retarget_cfg = RetargetConfig(
                    max_hip_roll_deg=180.0,
                    use_hand_wrist_ik=False,
                    hand_wrist_rot_weight=0.25,
                )
                retargeters: dict[int, HumanoidRetargeter] = {}
                tint_smoothers: dict[int, TemporalTintSmoother] = {}
                shot_models: dict[int, list[np.ndarray]] = {}
                shot_yaws: dict[int, np.ndarray] = {}
                slots: dict[int, _LoadedAvatar] = {}
                occ_map: dict[int, OcclusionEntry] = {}
                for tgt in shot_targets:
                    slot = avatar_cache[(tgt.avatar_glb.resolve(), tgt.mode)]
                    slots[tgt.target_id] = slot
                    retargeters[tgt.target_id] = HumanoidRetargeter(
                        config=video_retarget_cfg, rest_dirs=slot.rest_dirs
                    )
                    tint_smoothers[tgt.target_id] = TemporalTintSmoother(alpha=0.16)
                    occ_entry = preloaded_occ.get((shot.index, tgt.target_id))
                    if occ_entry is None and occlusion_loader is not None:
                        occ_entry = occlusion_loader(shot.index, tgt.target_id)
                    if occ_entry is not None:
                        occ_map[tgt.target_id] = occ_entry
                    tr = tracks_by_key.get((shot.index, tgt.target_id))
                    if tr is not None:
                        shot_models[tgt.target_id] = compute_shot_model_matrices(
                            tr,
                            slot.metrics,
                            vis_w,
                            vis_h,
                            mode=tgt.mode,
                            scale_margin=config.scale_margin,
                        )
                        shot_yaws[tgt.target_id] = compute_shot_yaw_series(tr, aspect)
                shot_has_occ = bool(occ_map)

                use_clean_bg = bool(clean_bg_by_shot and shot.index in clean_bg_by_shot)
                bg_video = clean_bg_by_shot[shot.index] if (clean_bg_by_shot and use_clean_bg) else meta.path
                bg_start = 0 if use_clean_bg else shot.start_frame
                bg_end = shot.frame_count if use_clean_bg else shot.end_frame
                need_orig_reader = use_clean_bg and shot_has_occ

                shot_written = 0
                last_frame: np.ndarray | None = None
                with contextlib.ExitStack() as stack:
                    bg_frames = stack.enter_context(FramePrefetcher(bg_video, bg_start, bg_end))
                    orig_iter = (
                        iter(
                            stack.enter_context(
                                FramePrefetcher(meta.path, shot.start_frame, shot.end_frame)
                            )
                        )
                        if need_orig_reader
                        else None
                    )

                    for local_i, (_, bg_rgb) in enumerate(bg_frames):
                        if local_i >= shot.frame_count:
                            break
                        if bg_rgb.shape[:2] != (meta.height, meta.width):
                            bg_rgb = bg_rgb[: meta.height, : meta.width]

                        orig_rgb: np.ndarray | None = None
                        if orig_iter is not None:
                            pair = next(orig_iter, None)
                            if pair is not None:
                                orig_rgb = pair[1]
                                if orig_rgb.shape[:2] != (meta.height, meta.width):
                                    orig_rgb = orig_rgb[: meta.height, : meta.width]

                        # Ordenar personajes de atrás hacia delante por profundidad real (si existe)
                        # o por su base inferior `y1` en pantalla.
                        ordered: list[tuple[float, TargetSpec, CharacterTrack]] = []
                        for tgt in shot_targets:
                            tr = tracks_by_key.get((shot.index, tgt.target_id))
                            if tr is None or local_i >= tr.frame_count or not tr.valid[local_i]:
                                continue
                            occ_entry = occ_map.get(tgt.target_id)
                            if occ_entry is not None and local_i < len(occ_entry[1]):
                                depth_key = float(occ_entry[1][local_i])
                            else:
                                depth_key = float(tr.boxes[local_i, 3])
                            ordered.append((depth_key, tgt, tr))
                        ordered.sort(key=lambda item: item[0])

                        if not ordered:
                            writer.write_rgb(bg_rgb)
                            last_frame = bg_rgb
                            shot_written += 1
                            _tick()
                            continue

                        np.copyto(out_buf, bg_rgb)
                        for _, tgt, tr in ordered:
                            models_list = shot_models.get(tgt.target_id)
                            if models_list is None or local_i >= len(models_list):
                                continue
                            slot = slots[tgt.target_id]
                            yaws = shot_yaws.get(tgt.target_id)
                            yaw_val = float(yaws[local_i]) if (yaws is not None and local_i < len(yaws)) else None
                            tf = track_frame_to_tracking_frame(
                                tr,
                                local_i,
                                fps=meta.fps,
                                image_aspect=aspect,
                                allow_mouth=config.use_audio_lipsync,
                                override_yaw_deg=yaw_val,
                            )
                            pose = retargeters[tgt.target_id].solve(tf, calibration=calibration)
                            # En video la posición global la controla `model`, no el balanceo libre.
                            pose.root_translation[:] = 0.0
                            if tgt.mode == "head":
                                _isolate_head_pose(pose, tf.head_euler_deg, tf.posture.body_yaw_deg)

                            fbo.clear_transparent()
                            slot.renderer.render_view(pose, view, proj, model=models_list[local_i])
                            rgba = fbo.read_rgba()

                            gain_rgb, lift_rgb = tint_smoothers[tgt.target_id].update(
                                bg_rgb,
                                tr.boxes[local_i],
                                tint_strength=config.tint_strength,
                            )
                            occ_entry = occ_map.get(tgt.target_id)
                            fg_occ = (
                                occ_entry[0][local_i]
                                if (occ_entry is not None and local_i < len(occ_entry[0]))
                                else None
                            )
                            has_fg_px = fg_occ is not None and bool(np.any(fg_occ))
                            # Solo se mezcla la zona del avatar (idéntico al frame completo).
                            composite_avatar_rgba_inplace(
                                out_buf,
                                rgba,
                                tint_strength=config.tint_strength,
                                fg_occlusion_mask=fg_occ if has_fg_px else None,
                                orig_rgb=(orig_rgb if (has_fg_px and orig_rgb is not None) else None),
                                tint_gain=gain_rgb,
                                shadow_lift=lift_rgb,
                            )

                        writer.write_rgb(out_buf)
                        last_frame = out_buf
                        shot_written += 1
                        _tick()

                # Si el fondo trae menos frames que el plano, repetir el último (o negro) para
                # mantener la duración exacta y el audio sincronizado.
                if shot_written < shot.frame_count:
                    filler = (
                        last_frame
                        if last_frame is not None
                        else np.zeros((meta.height, meta.width, 3), dtype=np.uint8)
                    )
                    for _ in range(shot.frame_count - shot_written):
                        writer.write_rgb(filler)
                        _tick()
                occ_map.clear()
    finally:
        for slot in avatar_cache.values():
            slot.renderer.release()
        fbo.release()
        ctx.release()

    return rendered
