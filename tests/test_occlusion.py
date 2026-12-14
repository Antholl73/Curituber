"""Pruebas unitarias para detección de oclusión mano-cara y Hold & Decay facial."""

from __future__ import annotations

import numpy as np

from curituber.assets.models import MODEL_SPECS, get_models_dir
from curituber.core.topology import FACE_LANDMARK_COUNT, LEFT_EAR, NOSE, RIGHT_EAR
from curituber.tracking.face import FaceTracker, RawFaceInference
from curituber.tracking.occlusion import OcclusionDetector, OcclusionState


def _make_face_image(cx: float = 0.5, cy: float = 0.4) -> np.ndarray:
    pts = np.zeros((FACE_LANDMARK_COUNT, 2), dtype=np.float32)
    pts[:468, 0] = cx
    pts[:468, 1] = cy
    # Óvalo facial
    pts[0] = [cx, cy + 0.05]
    pts[10] = [cx, cy - 0.14]
    pts[152] = [cx, cy + 0.14]
    pts[234] = [cx - 0.09, cy]
    pts[454] = [cx + 0.09, cy]
    # Boca
    pts[61] = [cx - 0.03, cy + 0.07]
    pts[291] = [cx + 0.03, cy + 0.07]
    pts[17] = [cx, cy + 0.09]
    return pts


def test_occlusion_detector_mouth_face_and_fallback() -> None:
    det = OcclusionDetector()
    face_img = _make_face_image(0.5, 0.4)
    pose_img = np.zeros((33, 2), dtype=np.float32)
    pose_vis = np.zeros((33,), dtype=np.float32)

    # Mano fuera de la cara
    hand_far = np.full((21, 2), 0.15, dtype=np.float32)
    occ_clear = det.update(
        timestamp_s=0.0,
        face_detected=True,
        face_image=face_img,
        pose_detected=False,
        pose_image=pose_img,
        pose_visibility=pose_vis,
        left_hand_detected=True,
        left_hand_image=hand_far,
        right_hand_detected=False,
        right_hand_image=hand_far,
    )
    assert occ_clear.hand_over_face is False
    assert occ_clear.hand_over_mouth is False

    # Mano sobre la frente/ojos (cara sí, boca no)
    hand_eyes = np.full((21, 2), 0.50, dtype=np.float32)
    hand_eyes[:, 1] = 0.32
    occ_eyes = det.update(
        timestamp_s=0.05,
        face_detected=True,
        face_image=face_img,
        pose_detected=False,
        pose_image=pose_img,
        pose_visibility=pose_vis,
        left_hand_detected=True,
        left_hand_image=hand_eyes,
        right_hand_detected=False,
        right_hand_image=hand_far,
    )
    assert occ_eyes.hand_over_face is True
    assert occ_eyes.hand_over_mouth is False

    # Mano sobre la boca, incluso si FaceLandmarker se cae justo ese instante
    hand_mouth = np.full((21, 2), 0.50, dtype=np.float32)
    hand_mouth[:, 1] = 0.47
    occ_mouth = det.update(
        timestamp_s=0.20,
        face_detected=False,
        face_image=face_img,
        pose_detected=True,
        pose_image=pose_img,
        pose_visibility=pose_vis,
        left_hand_detected=False,
        left_hand_image=hand_far,
        right_hand_detected=True,
        right_hand_image=hand_mouth,
    )
    assert occ_mouth.hand_over_face is True
    assert occ_mouth.hand_over_mouth is True

    # Respaldo solo por Pose cuando nunca hubo detección facial previa
    det2 = OcclusionDetector()
    pose_img[NOSE] = [0.5, 0.4]
    pose_img[LEFT_EAR] = [0.56, 0.4]
    pose_img[RIGHT_EAR] = [0.44, 0.4]
    pose_vis[[NOSE, LEFT_EAR, RIGHT_EAR]] = 0.9
    occ_pose = det2.update(
        timestamp_s=0.0,
        face_detected=False,
        face_image=np.zeros((FACE_LANDMARK_COUNT, 2), dtype=np.float32),
        pose_detected=True,
        pose_image=pose_img,
        pose_visibility=pose_vis,
        left_hand_detected=True,
        left_hand_image=hand_mouth,
        right_hand_detected=False,
        right_hand_image=hand_far,
    )
    assert occ_pose.hand_over_face is True


def test_face_tracker_hold_decay_spike_rejection_and_autoblink() -> None:
    model_path = get_models_dir() / MODEL_SPECS["face"].filename
    tracker = FaceTracker(model_path)
    try:
        face_img = _make_face_image()
        raw_ok = RawFaceInference(
            detected=True,
            has_landmarks=True,
            has_blendshapes=True,
            raw_image=face_img,
            head_rot=np.eye(3, dtype=np.float32),
            raw_euler=np.array([0.0, 25.0, 0.0], dtype=np.float32),
        )
        out0 = tracker.stabilize(raw_ok, ts_s=0.0, occlusion=OcclusionState(False, False))
        assert abs(float(out0.head_euler_deg[1]) - 25.0) < 1e-3

        # Pico de +50° mientras la mano tapa la cara debe ser ignorado
        raw_spike = RawFaceInference(
            detected=True,
            has_landmarks=True,
            has_blendshapes=True,
            raw_image=face_img,
            head_rot=np.eye(3, dtype=np.float32),
            raw_euler=np.array([0.0, -35.0, 0.0], dtype=np.float32),
        )
        out_occ = tracker.stabilize(raw_spike, ts_s=0.05, occlusion=OcclusionState(True, True))
        assert float(out_occ.head_euler_deg[1]) > 20.0

        # Al perder la cara brevemente (0.20s <= HOLD_WINDOW_S), mantiene 25° sin latigazo
        raw_lost = RawFaceInference(False, False, False, face_img, None, None)
        out_hold = tracker.stabilize(raw_lost, ts_s=0.25, occlusion=OcclusionState(True, False))
        assert out_hold.pose_confidence == 1.0
        assert float(out_hold.head_euler_deg[1]) > 20.0

        # En ventana de decaimiento (0.90s), baja suavemente sin saltar de golpe a 0°
        out_decay = tracker.stabilize(raw_lost, ts_s=0.90, occlusion=OcclusionState(False, False))
        assert 0.0 < out_decay.pose_confidence < 1.0
        assert 0.0 < float(out_decay.head_euler_deg[1]) < 24.0

        # Tras perder la cara >1.4s parpadea solo, con ritmo humano: en 10 s hay al menos un
        # parpadeo completo y el ojo pasa casi todo el tiempo abierto.
        blinks = []
        for i in range(500):
            out = tracker.stabilize(
                raw_lost, ts_s=2.0 + 0.02 * i, occlusion=OcclusionState(False, False)
            )
            assert out.pose_confidence == 0.0
            blinks.append(out.blendshapes["eyeBlinkLeft"])
        assert max(blinks) > 0.95 and sum(b > 0.5 for b in blinks) < 40
        assert out.blendshapes["eyeBlinkLeft"] == out.blendshapes["eyeBlinkRight"]
    finally:
        tracker.close()
