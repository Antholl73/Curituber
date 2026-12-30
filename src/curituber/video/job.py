"""Caché y persistencia reanudable por video en `cache/video_jobs/<stem>_<hash>/`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from curituber.assets.mannequin import get_cache_dir
from curituber.video.contracts import (
    CharacterTrack,
    Shot,
    TargetSpec,
    VideoMeta,
    clean_bg_signature,
    mask_signature,
    occlusion_signature,
    track_signature,
)

VIDEO_PIPELINE_VERSION = "video-v8"
_HASH_CHUNK = 256 * 1024


def compute_video_fingerprint(video_path: Path) -> str:
    """Huella rápida y estable del archivo (tamaño + inicio + fin + versión de pipeline)."""
    src = Path(video_path)
    stat = src.stat()
    h = hashlib.sha256()
    h.update(VIDEO_PIPELINE_VERSION.encode())
    h.update(f":{stat.st_size}:".encode())
    with src.open("rb") as f:
        head = f.read(_HASH_CHUNK)
        h.update(head)
        if stat.st_size > _HASH_CHUNK:
            f.seek(max(0, stat.st_size - _HASH_CHUNK))
            h.update(f.read(_HASH_CHUNK))
    return h.hexdigest()[:12]


def compute_job_dir(video_path: Path, cache_dir: Path | None = None) -> Path:
    """Ruta determinista del directorio de trabajo para `video_path`."""
    digest = compute_video_fingerprint(video_path)
    stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in video_path.stem)[:32]
    root = get_cache_dir(cache_dir) / "video_jobs"
    return root / f"{stem or 'clip'}_{digest}"


def video_cache_summary(cache_dir: Path | None = None) -> tuple[int, float]:
    """Devuelve `(trabajos_o_archivos, total_mb)` dentro de `cache/video_jobs/`."""
    root = get_cache_dir(cache_dir) / "video_jobs"
    if not root.is_dir():
        return 0, 0.0
    entries = list(root.iterdir())
    total_bytes = 0
    for item in entries:
        if item.is_file():
            total_bytes += item.stat().st_size
        elif item.is_dir():
            for sub in item.rglob("*"):
                if sub.is_file():
                    total_bytes += sub.stat().st_size
    return len(entries), total_bytes / (1024.0 * 1024.0)


def clear_video_cache(cache_dir: Path | None = None) -> int:
    """Elimina los trabajos cacheados en `cache/video_jobs/` y devuelve cuántos borró."""
    root = get_cache_dir(cache_dir) / "video_jobs"
    if not root.is_dir():
        return 0
    removed = 0
    for item in list(root.iterdir()):
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
            removed += 1
        elif item.is_file():
            item.unlink(missing_ok=True)
            removed += 1
    return removed


class VideoJob:
    """Gestiona los artefactos intermedios de un clip (cortes, objetivos, tracks, máscaras)."""

    def __init__(self, job_dir: Path) -> None:
        self.root = Path(job_dir)
        self.masks_dir = self.root / "masks"
        self.clean_bg_dir = self.root / "clean_bg"
        self.tracks_dir = self.root / "tracks"
        self.depth_dir = self.root / "depth"

    def ensure_dirs(self) -> None:
        for folder in (
            self.root,
            self.masks_dir,
            self.clean_bg_dir,
            self.tracks_dir,
            self.depth_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"

    @property
    def shots_path(self) -> Path:
        return self.root / "shots.json"

    @property
    def targets_path(self) -> Path:
        return self.root / "targets.json"

    @property
    def shots_params_path(self) -> Path:
        return self.root / "shots_params.json"

    def preview_job(self, limit_frames: int) -> VideoJob:
        """Trabajo aparte para la vista previa de los primeros `limit_frames` frames.

        Vive dentro del trabajo principal para que sus artefactos (planos recortados, máscaras,
        poses) nunca pisen el caché del render completo.
        """
        return VideoJob(self.root / f"preview_{int(limit_frames):06d}")

    def track_path(self, shot_index: int, target_id: int) -> Path:
        return self.tracks_dir / f"shot_{shot_index:03d}_target_{target_id:02d}.npz"

    def mask_path(self, shot_index: int, target_id: int) -> Path:
        return self.masks_dir / f"shot_{shot_index:03d}_target_{target_id:02d}.npz"

    def mask_matches(
        self, shot_index: int, target_id: int, expected_sig: str, *, stride: int = 0
    ) -> bool:
        """True si la máscara cacheada existe y corresponde a los mismos clics (`expected_sig`).

        Con `stride > 0` (paso pedido explícitamente) exige además que se calculara con ese paso;
        con `stride = 0` (auto) acepta la que haya, sea del paso de CPU o del de GPU.
        """
        src = self.mask_path(shot_index, target_id)
        if not src.is_file():
            return False
        try:
            with np.load(src) as data:
                if "prompts_sig" not in data:
                    return False
                if str(data["prompts_sig"].item()) != expected_sig:
                    return False
                if int(stride) > 0:
                    return "stride" in data and int(data["stride"]) == int(stride)
                return True
        except Exception:
            return False

    def mask_sig(self, shot_index: int, target_id: int) -> str | None:
        """Identidad del contenido de la máscara guardada (None si no existe).

        Las máscaras antiguas sin `mask_sig` usan sus clics + `legacy` como identidad estable.
        """
        src = self.mask_path(shot_index, target_id)
        if not src.is_file():
            return None
        try:
            with np.load(src) as data:
                if "mask_sig" in data:
                    return str(data["mask_sig"].item())
                if "prompts_sig" in data:
                    return mask_signature(str(data["prompts_sig"].item()), -1)
        except Exception:
            return None
        return None

    def clean_bg_path(self, shot_index: int) -> Path:
        return self.clean_bg_dir / f"shot_{shot_index:03d}.mp4"

    def clean_bg_meta_path(self, shot_index: int) -> Path:
        return self.clean_bg_dir / f"shot_{shot_index:03d}.json"

    def save_clean_bg_sig(self, shot_index: int, sig: str, *, empty: bool = False) -> None:
        """Guarda la firma del fondo limpio; `empty=True` marca que no había nada que borrar."""
        self.ensure_dirs()
        payload: dict[str, object] = {"sig": sig}
        if empty:
            payload["empty"] = True
        self.clean_bg_meta_path(shot_index).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def clean_bg_matches(self, shot_index: int, expected_sig: str) -> bool:
        """True si el fondo limpio del plano está al día con las máscaras `body` actuales.

        También es True si ya se comprobó que las máscaras estaban vacías (no hay MP4 que hacer):
        así ese plano no se reintenta en cada ejecución.
        """
        meta = self.clean_bg_meta_path(shot_index)
        if not meta.is_file():
            return False
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            return False
        if str(data.get("sig", "")) != expected_sig:
            return False
        return bool(data.get("empty", False)) or self.clean_bg_path(shot_index).is_file()

    def occlusion_path(self, shot_index: int, target_id: int) -> Path:
        return self.depth_dir / f"shot_{shot_index:03d}_target_{target_id:02d}.npz"

    def occlusion_matches(self, shot_index: int, target_id: int, expected_sig: str) -> bool:
        """True si el caché de oclusión existe y coincide con las máscaras actuales del plano."""
        src = self.occlusion_path(shot_index, target_id)
        if not src.is_file():
            return False
        try:
            with np.load(src) as data:
                if "occlusion_sig" not in data:
                    return False
                return str(data["occlusion_sig"].item()) == expected_sig
        except Exception:
            return False

    def load_occlusion(self, shot_index: int, target_id: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Devuelve `(fg_masks_u8, target_depth_f32)` o None si no existe caché de oclusión."""
        src = self.occlusion_path(shot_index, target_id)
        if not src.is_file():
            return None
        with np.load(src) as data:
            if "fg_masks" not in data or "target_depth" not in data:
                return None
            return (
                np.asarray(data["fg_masks"], dtype=np.uint8),
                np.asarray(data["target_depth"], dtype=np.float32),
            )

    def save_meta(self, meta: VideoMeta) -> None:
        self.ensure_dirs()
        self.meta_path.write_text(
            json.dumps(meta.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load_meta(self) -> VideoMeta | None:
        if not self.meta_path.is_file():
            return None
        return VideoMeta.from_dict(json.loads(self.meta_path.read_text(encoding="utf-8")))

    def save_shots(self, shots: list[Shot], params: dict[str, object] | None = None) -> None:
        """Guarda los planos y, si se pasan, los parámetros con que se detectaron."""
        self.ensure_dirs()
        payload = [s.to_dict() for s in shots]
        self.shots_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if params is not None:
            self.shots_params_path.write_text(
                json.dumps(params, indent=2, sort_keys=True), encoding="utf-8"
            )
        else:
            self.shots_params_path.unlink(missing_ok=True)

    def load_shots_params(self) -> dict[str, object] | None:
        """Parámetros de detección de los planos guardados (None si no constan)."""
        if not self.shots_params_path.is_file():
            return None
        try:
            data = json.loads(self.shots_params_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def load_shots(self) -> list[Shot] | None:
        if not self.shots_path.is_file():
            return None
        raw = json.loads(self.shots_path.read_text(encoding="utf-8"))
        return [Shot.from_dict(item) for item in raw]

    def save_targets(self, targets: list[TargetSpec]) -> None:
        self.ensure_dirs()
        payload = [t.to_dict() for t in targets]
        self.targets_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load_targets(self) -> list[TargetSpec] | None:
        if not self.targets_path.is_file():
            return None
        raw = json.loads(self.targets_path.read_text(encoding="utf-8"))
        return [TargetSpec.from_dict(item) for item in raw]

    def track_matches(self, shot_index: int, target_id: int, expected_sig: str) -> bool:
        """True si la pose cacheada existe y se calculó para el mismo plano/máscara/boca."""
        src = self.track_path(shot_index, target_id)
        if not src.is_file():
            return False
        try:
            with np.load(src) as data:
                return "track_sig" in data and str(data["track_sig"].item()) == expected_sig
        except Exception:
            return False

    # --- Firmas compartidas por el proceso principal y los subprocesos -------------------------

    def masked_targets_by_shot(
        self, shots: list[Shot], targets: list[TargetSpec]
    ) -> dict[int, list[TargetSpec]]:
        """Objetivos con clics y máscara ya calculada, agrupados por plano (ordenados por id)."""
        valid = {s.index for s in shots}
        out: dict[int, list[TargetSpec]] = {}
        for t in targets:
            if t.prompts and t.shot_index in valid and self.mask_path(t.shot_index, t.target_id).is_file():
                out.setdefault(t.shot_index, []).append(t)
        for lst in out.values():
            lst.sort(key=lambda x: x.target_id)
        return out

    def body_targets_by_shot(
        self, shots: list[Shot], targets: list[TargetSpec]
    ) -> dict[int, list[TargetSpec]]:
        """Como `masked_targets_by_shot`, pero solo modo `body` (los que se borran del fondo)."""
        out: dict[int, list[TargetSpec]] = {}
        for s_idx, lst in self.masked_targets_by_shot(shots, targets).items():
            body = [t for t in lst if t.mode == "body"]
            if body:
                out[s_idx] = body
        return out

    def clean_bg_sig_for(self, shot_index: int, body_targets: list[TargetSpec], inpaint_stride: int) -> str:
        sigs = [self.mask_sig(shot_index, t.target_id) or "" for t in sorted(body_targets, key=lambda x: x.target_id)]
        return clean_bg_signature(sigs, inpaint_stride)

    def occlusion_sig_for(self, shot_index: int, targets: list[TargetSpec], occlusion_stride: int) -> str:
        entries = [
            (t.target_id, t.mode, self.mask_sig(shot_index, t.target_id) or "")
            for t in sorted(targets, key=lambda x: x.target_id)
        ]
        return occlusion_signature(entries, occlusion_stride)

    def track_sig_for(self, target: TargetSpec, shot: Shot, *, mouth_motion: bool) -> str:
        mask_sig = self.mask_sig(shot.index, target.target_id) if target.prompts else None
        return track_signature(target, shot, mask_sig=mask_sig, mouth_motion=mouth_motion)

    def track_pose_reusable(self, target: TargetSpec, shot: Shot, *, mouth_motion: bool) -> bool:
        """True si la pose cacheada vale y solo cambia la boca (leerla o quitarla, sin repetir la pose)."""
        other = self.track_sig_for(target, shot, mouth_motion=not mouth_motion)
        return self.track_matches(shot.index, target.target_id, other)

    def save_track(self, track: CharacterTrack, sig: str = "") -> Path:
        self.ensure_dirs()
        dst = self.track_path(track.shot_index, track.target_id)
        arrays: dict[str, np.ndarray] = {
            "track_sig": np.array(sig),
            "target_id": np.int32(track.target_id),
            "shot_index": np.int32(track.shot_index),
            "start_frame": np.int32(track.start_frame),
            "end_frame": np.int32(track.end_frame),
            "pose_2d": track.pose_2d.astype(np.float32),
            "boxes": track.boxes.astype(np.float32),
            "mouth_open": track.mouth_open.astype(np.float32),
            "valid": track.valid.astype(np.bool_),
        }
        if track.pose_depth is not None:
            arrays["pose_depth"] = track.pose_depth.astype(np.float32)
        if track.left_hand_world is not None and track.left_hand_valid is not None:
            arrays["left_hand_world"] = track.left_hand_world.astype(np.float32)
            arrays["left_hand_image"] = track.left_hand_image.astype(np.float32)  # type: ignore[union-attr]
            arrays["left_hand_openness"] = track.left_hand_openness.astype(np.float32)  # type: ignore[union-attr]
            arrays["left_hand_valid"] = track.left_hand_valid.astype(np.bool_)
        if track.right_hand_world is not None and track.right_hand_valid is not None:
            arrays["right_hand_world"] = track.right_hand_world.astype(np.float32)
            arrays["right_hand_image"] = track.right_hand_image.astype(np.float32)  # type: ignore[union-attr]
            arrays["right_hand_openness"] = track.right_hand_openness.astype(np.float32)  # type: ignore[union-attr]
            arrays["right_hand_valid"] = track.right_hand_valid.astype(np.bool_)
        np.savez_compressed(dst, **arrays)  # type: ignore[arg-type]
        return dst

    def load_track(self, shot_index: int, target_id: int) -> CharacterTrack | None:
        src = self.track_path(shot_index, target_id)
        if not src.is_file():
            return None
        with np.load(src) as data:
            has_d = "pose_depth" in data
            has_l = "left_hand_world" in data and "left_hand_valid" in data
            has_r = "right_hand_world" in data and "right_hand_valid" in data
            return CharacterTrack(
                target_id=int(data["target_id"]),
                shot_index=int(data["shot_index"]),
                start_frame=int(data["start_frame"]),
                end_frame=int(data["end_frame"]),
                pose_2d=np.asarray(data["pose_2d"], dtype=np.float32),
                boxes=np.asarray(data["boxes"], dtype=np.float32),
                mouth_open=np.asarray(data["mouth_open"], dtype=np.float32),
                valid=np.asarray(data["valid"], dtype=np.bool_),
                pose_depth=np.asarray(data["pose_depth"], dtype=np.float32) if has_d else None,
                left_hand_world=np.asarray(data["left_hand_world"], dtype=np.float32) if has_l else None,
                left_hand_image=np.asarray(data["left_hand_image"], dtype=np.float32) if has_l else None,
                left_hand_openness=np.asarray(data["left_hand_openness"], dtype=np.float32) if has_l else None,
                left_hand_valid=np.asarray(data["left_hand_valid"], dtype=np.bool_) if has_l else None,
                right_hand_world=np.asarray(data["right_hand_world"], dtype=np.float32) if has_r else None,
                right_hand_image=np.asarray(data["right_hand_image"], dtype=np.float32) if has_r else None,
                right_hand_openness=np.asarray(data["right_hand_openness"], dtype=np.float32) if has_r else None,
                right_hand_valid=np.asarray(data["right_hand_valid"], dtype=np.bool_) if has_r else None,
            )
