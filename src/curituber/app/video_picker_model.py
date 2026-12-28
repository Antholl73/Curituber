"""Modelo de estado puro para el selector interactivo de planos y personajes en video.

Separado de GLFW/OpenGL y de ONNX para poder probar toda la lógica de selección multi-personaje
y el parseo de objetivos CLI sin abrir ventanas.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

from curituber.video.contracts import PointPrompt, Shot, SwapMode, TargetSpec


@dataclass(frozen=True)
class AvatarOption:
    """Avatar disponible para asignar a un personaje seleccionado."""

    name: str
    glb_path: Path


@dataclass
class PickedTarget:
    """Estado mutable de un personaje seleccionado dentro de un plano."""

    target_id: int
    avatar_idx: int
    mode: SwapMode
    init_frame: int
    prompts: list[PointPrompt] = field(default_factory=list)


class VideoPickerModel:
    """Gestiona planos, frame visible, múltiples personajes, clics +/-, modo y avatar."""

    def __init__(
        self,
        shots: list[Shot],
        avatars: list[AvatarOption],
        *,
        default_mode: SwapMode = "body",
        initial_targets: list[TargetSpec] | None = None,
    ) -> None:
        if not shots:
            raise ValueError("Se necesita al menos un plano para abrir el selector.")
        if not avatars:
            raise ValueError("Se necesita al menos un avatar disponible.")
        self.shots = list(shots)
        self.avatars = list(avatars)
        self.default_mode: SwapMode = default_mode

        self._targets: dict[int, list[PickedTarget]] = {s.index: [] for s in self.shots}
        self._active_idx: dict[int, int] = {s.index: 0 for s in self.shots}
        self.shot_pos: int = 0
        self.frame_index: int = self.shots[0].start_frame
        # Historial para «Deshacer»: cada acción que cambia la selección guarda el estado previo.
        self._undo: list[tuple[str, dict[int, list[PickedTarget]], dict[int, int], int, int]] = []
        self.last_notice: str = ""  # Aviso de la última acción (p. ej. clics reiniciados)

        if initial_targets:
            by_path = {a.glb_path.resolve(): i for i, a in enumerate(self.avatars)}
            for spec in initial_targets:
                if spec.shot_index not in self._targets:
                    continue
                sh = self._shot_by_index(spec.shot_index)
                av_i = by_path.get(spec.avatar_glb.resolve(), 0)
                init_f = (
                    sh.start_frame
                    if spec.init_frame is None
                    else max(sh.start_frame, min(sh.end_frame - 1, int(spec.init_frame)))
                )
                self._targets[spec.shot_index].append(
                    PickedTarget(
                        target_id=spec.target_id,
                        avatar_idx=av_i,
                        mode=spec.mode,
                        init_frame=init_f,
                        prompts=list(spec.prompts),
                    )
                )

        # Garantizar un personaje listo para clicar en el primer plano.
        first_s = self.current_shot
        if not self._targets[first_s.index]:
            self._targets[first_s.index].append(
                PickedTarget(
                    target_id=0,
                    avatar_idx=0,
                    mode=self.default_mode,
                    init_frame=first_s.start_frame,
                )
            )
        else:
            self.frame_index = self._targets[first_s.index][0].init_frame

    def _shot_by_index(self, shot_index: int) -> Shot:
        for s in self.shots:
            if s.index == shot_index:
                return s
        return self.shots[0]

    @property
    def current_shot(self) -> Shot:
        return self.shots[self.shot_pos]

    @property
    def shot_targets(self) -> list[PickedTarget]:
        return self._targets[self.current_shot.index]

    @property
    def active_target_idx(self) -> int:
        tgts = self.shot_targets
        if not tgts:
            return -1
        idx = self._active_idx.get(self.current_shot.index, 0)
        return max(0, min(len(tgts) - 1, idx))

    @property
    def active_target(self) -> PickedTarget | None:
        idx = self.active_target_idx
        return self.shot_targets[idx] if idx >= 0 else None

    @property
    def total_frames(self) -> int:
        return max(1, int(self.shots[-1].end_frame))

    def shot_for_frame(self, frame_idx: int) -> int:
        """Índice en `self.shots` del plano que contiene `frame_idx`."""
        for pos, sh in enumerate(self.shots):
            if sh.start_frame <= frame_idx < sh.end_frame:
                return pos
        return 0 if frame_idx < self.shots[0].start_frame else (len(self.shots) - 1)

    def seek_frame(self, frame_idx: int) -> None:
        """Salta a cualquier frame del clip y sincroniza el plano activo automáticamente."""
        clamped = max(0, min(self.total_frames - 1, int(frame_idx)))
        self.shot_pos = self.shot_for_frame(clamped)
        self.frame_index = clamped

    def set_shot(self, pos: int) -> None:
        self.shot_pos = max(0, min(len(self.shots) - 1, int(pos)))
        sh = self.current_shot
        tgts = self.shot_targets
        if tgts:
            act = tgts[self.active_target_idx]
            self.frame_index = max(sh.start_frame, min(sh.end_frame - 1, act.init_frame))
        else:
            self.frame_index = sh.start_frame

    def next_shot(self) -> None:
        self.set_shot(self.shot_pos + 1)

    def prev_shot(self) -> None:
        self.set_shot(self.shot_pos - 1)

    def step_frame(self, delta: int) -> None:
        """Avanza o retrocede `delta` frames a lo largo de todo el video (cruzando planos)."""
        self.seek_frame(self.frame_index + int(delta))

    def shot_has_selection(self, shot_index: int) -> bool:
        return any(any(p.positive for p in t.prompts) for t in self._targets.get(shot_index, ()))

    def targets_in_shot(self, shot_index: int) -> list[PickedTarget]:
        """Personajes del plano en orden (su posición decide su color en pantalla)."""
        return list(self._targets.get(shot_index, ()))

    def has_selection(self) -> bool:
        return self.summary_counts()[0] > 0

    def _push_undo(self, label: str) -> None:
        self._undo.append(
            (label, copy.deepcopy(self._targets), dict(self._active_idx), self.shot_pos, self.frame_index)
        )
        del self._undo[:-100]

    def undo(self) -> str | None:
        """Deshace la última acción (clic, quitar personaje, vaciar plano, modo...).

        Devuelve el nombre de lo deshecho o None si no había nada.
        """
        if not self._undo:
            return None
        label, targets, active, shot_pos, frame = self._undo.pop()
        self._targets = targets
        self._active_idx = active
        self.shot_pos = max(0, min(len(self.shots) - 1, shot_pos))
        self.frame_index = frame
        return label

    def all_targets(self) -> list[PickedTarget]:
        out: list[PickedTarget] = []
        for sh in self.shots:
            out.extend(self._targets[sh.index])
        return out

    def _ensure_active_target(self) -> PickedTarget:
        tgts = self.shot_targets
        if not tgts:
            tgt = PickedTarget(
                target_id=0,
                avatar_idx=0,
                mode=self.default_mode,
                init_frame=self.frame_index,
            )
            tgts.append(tgt)
            self._active_idx[self.current_shot.index] = 0
            return tgt
        return tgts[self.active_target_idx]

    def add_point(self, x: float, y: float, *, positive: bool = True) -> PickedTarget:
        """Añade un clic positivo (+) o negativo (-) en coordenadas normalizadas `[0..1]`."""
        self._push_undo("clic")
        tgt = self._ensure_active_target()
        cx = max(0.0, min(1.0, float(x)))
        cy = max(0.0, min(1.0, float(y)))
        self.last_notice = ""
        # Si el usuario se movió a otro frame, fijar este como nuevo frame semilla para no mezclar
        # coordenadas de dos instantes distintos.
        if not tgt.prompts or tgt.init_frame != self.frame_index:
            if tgt.prompts:
                self.last_notice = (
                    f"Personaje #{self.active_target_idx + 1}: sus clics del frame {tgt.init_frame + 1} "
                    f"se cambiaron a este frame (Z deshace)"
                )
            tgt.init_frame = self.frame_index
            tgt.prompts = []
        tgt.prompts.append(PointPrompt(cx, cy, positive=positive))
        return tgt

    def undo_point(self) -> bool:
        tgt = self.active_target
        if tgt is None or not tgt.prompts:
            return False
        tgt.prompts.pop()
        return True

    def add_target(self) -> PickedTarget:
        """Añade un nuevo personaje en el plano actual (ciclando avatar automáticamente)."""
        self._push_undo("añadir personaje")
        tgts = self.shot_targets
        next_id = max((t.target_id for t in tgts), default=-1) + 1
        av_idx = len(tgts) % len(self.avatars)
        tgt = PickedTarget(
            target_id=next_id,
            avatar_idx=av_idx,
            mode=self.default_mode,
            init_frame=self.frame_index,
        )
        tgts.append(tgt)
        self._active_idx[self.current_shot.index] = len(tgts) - 1
        return tgt

    def cycle_target(self) -> None:
        tgts = self.shot_targets
        if len(tgts) <= 1:
            return
        nxt = (self.active_target_idx + 1) % len(tgts)
        self._active_idx[self.current_shot.index] = nxt
        self.frame_index = tgts[nxt].init_frame

    def remove_active_target(self) -> None:
        tgts = self.shot_targets
        idx = self.active_target_idx
        if idx < 0:
            return
        self._push_undo("quitar personaje")
        tgts.pop(idx)
        self._active_idx[self.current_shot.index] = max(0, min(idx, len(tgts) - 1))

    def clear_shot(self) -> None:
        if self._targets[self.current_shot.index]:
            self._push_undo("vaciar plano")
        self._targets[self.current_shot.index] = []
        self._active_idx[self.current_shot.index] = 0

    def toggle_mode(self) -> None:
        self._push_undo("cambiar modo")
        tgt = self._ensure_active_target()
        tgt.mode = "head" if tgt.mode == "body" else "body"

    def cycle_avatar(self) -> None:
        self._push_undo("cambiar avatar")
        tgt = self._ensure_active_target()
        tgt.avatar_idx = (tgt.avatar_idx + 1) % len(self.avatars)

    def set_avatar_slot(self, slot_1based: int) -> None:
        if 1 <= slot_1based <= len(self.avatars):
            self._push_undo("cambiar avatar")
            tgt = self._ensure_active_target()
            tgt.avatar_idx = slot_1based - 1

    def avatar_for(self, tgt: PickedTarget) -> AvatarOption:
        return self.avatars[tgt.avatar_idx % len(self.avatars)]

    def summary_counts(self) -> tuple[int, int]:
        """Devuelve `(personajes_con_clics, planos_con_al_menos_uno)`."""
        total = 0
        shots_ok = 0
        for sh in self.shots:
            valid_in_shot = [
                t for t in self._targets[sh.index] if any(p.positive for p in t.prompts)
            ]
            if valid_in_shot:
                shots_ok += 1
                total += len(valid_in_shot)
        return total, shots_ok

    def build_targets(self) -> list[TargetSpec]:
        """Construye los `TargetSpec` definitivos listos para `swap_video(..., targets=...)`."""
        specs: list[TargetSpec] = []
        for sh in self.shots:
            tid = 0
            for tgt in self._targets[sh.index]:
                if not any(p.positive for p in tgt.prompts):
                    continue
                av = self.avatar_for(tgt)
                specs.append(
                    TargetSpec(
                        target_id=tid,
                        shot_index=sh.index,
                        avatar_glb=av.glb_path,
                        mode=tgt.mode,
                        prompts=tuple(tgt.prompts),
                        init_frame=tgt.init_frame,
                    )
                )
                tid += 1
        return specs


def parse_cli_target_specs(
    raw_specs: list[str],
    shots: list[Shot],
    default_avatar: Path,
    default_mode: SwapMode = "body",
) -> list[TargetSpec]:
    """Parsea argumentos `--target SHOT:X,Y[;[-]X2,Y2][@FRAME][:MODE[:GLB]]`.

    Ejemplos:
      - `0:0.32,0.55` -> plano 0, punto positivo (0.32, 0.55), modo y avatar por defecto.
      - `0:0.70,0.52;-0.50,0.50@12:head:cache/avatars/otro.glb` -> 1 pos + 1 neg en frame 12.
    """
    shots_by_idx = {s.index: s for s in shots}
    next_id_by_shot: dict[int, int] = {}
    out: list[TargetSpec] = []

    for item in raw_specs:
        parts = item.split(":")
        if len(parts) < 2:
            raise ValueError(
                f"Formato --target inválido '{item}': usa SHOT:X,Y[:body|head[:ruta.glb]]."
            )
        shot_idx = int(parts[0].strip())
        if shot_idx not in shots_by_idx:
            raise ValueError(
                f"Plano {shot_idx} fuera de rango en --target '{item}' (disponibles: {sorted(shots_by_idx)})."
            )
        sh = shots_by_idx[shot_idx]

        pts_raw = parts[1].strip()
        init_frame: int | None = sh.start_frame
        if "@" in pts_raw:
            pts_raw, frame_s = pts_raw.rsplit("@", 1)
            init_frame = max(sh.start_frame, min(sh.end_frame - 1, int(frame_s.strip())))

        prompts: list[PointPrompt] = []
        for token in pts_raw.split(";"):
            tok = token.strip()
            if not tok:
                continue
            positive = True
            if tok.startswith("-"):
                positive = False
                tok = tok[1:].strip()
            elif tok.startswith("+"):
                tok = tok[1:].strip()
            xy = tok.split(",")
            if len(xy) != 2:
                raise ValueError(f"Punto inválido '{token}' en --target '{item}': usa X,Y.")
            prompts.append(
                PointPrompt(
                    x=max(0.0, min(1.0, float(xy[0]))),
                    y=max(0.0, min(1.0, float(xy[1]))),
                    positive=positive,
                )
            )
        if not any(p.positive for p in prompts):
            raise ValueError(f"--target '{item}' necesita al menos un punto positivo.")

        mode: SwapMode = default_mode
        if len(parts) >= 3 and parts[2].strip():
            raw_m = parts[2].strip().lower()
            if raw_m not in ("body", "head"):
                raise ValueError(f"Modo inválido '{raw_m}' en --target '{item}': usa body o head.")
            mode = "head" if raw_m == "head" else "body"

        avatar = default_avatar
        if len(parts) >= 4 and parts[3].strip():
            avatar = Path(":".join(parts[3:]).strip()).resolve()
            if not avatar.is_file():
                raise FileNotFoundError(f"No se encontró el avatar en --target: {avatar}")

        tid = next_id_by_shot.get(shot_idx, 0)
        next_id_by_shot[shot_idx] = tid + 1
        out.append(
            TargetSpec(
                target_id=tid,
                shot_index=shot_idx,
                avatar_glb=avatar,
                mode=mode,
                prompts=tuple(prompts),
                init_frame=init_frame,
            )
        )
    return out
