"""Constantes de topología e índices anatómicos de MediaPipe (Pose, Hand, Face)."""

from __future__ import annotations

# Índices clave de MediaPipe Pose (33 landmarks)
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_POSE_HAND_INDICES = (17, 19, 21)  # Meñique, índice y pulgar de Pose
RIGHT_POSE_HAND_INDICES = (18, 20, 22)
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

UPPER_BODY_INDICES = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
LOWER_BODY_INDICES = (LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)

FACE_LANDMARK_COUNT = 478
HAND_LANDMARK_COUNT = 21
POSE_LANDMARK_COUNT = 33

# 51 blendshapes ARKit entregados por MediaPipe FaceLandmarker (excluye '_neutral').
BLENDSHAPE_KEYS: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
)
BLENDSHAPE_INDEX: dict[str, int] = {name: i for i, name in enumerate(BLENDSHAPE_KEYS)}

POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
)

FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)

_FACE_CONN_NAMES = {
    "FACE_OVAL_CONNECTIONS",
    "FACE_LIPS_CONNECTIONS",
    "FACE_EYE_CONNECTIONS",
    "FACE_IRIS_CONNECTIONS",
    "FACE_EYEBROW_CONNECTIONS",
}


def __getattr__(name: str) -> tuple[tuple[int, int], ...]:
    """Carga diferida de conexiones faciales para no importar MediaPipe al arrancar el CLI/menú."""
    if name not in _FACE_CONN_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from mediapipe.tasks.python import vision as mp_vision

    conns = mp_vision.FaceLandmarksConnections
    resolved: dict[str, tuple[tuple[int, int], ...]] = {
        "FACE_OVAL_CONNECTIONS": tuple((c.start, c.end) for c in conns.FACE_LANDMARKS_FACE_OVAL),
        "FACE_LIPS_CONNECTIONS": tuple((c.start, c.end) for c in conns.FACE_LANDMARKS_LIPS),
        "FACE_EYE_CONNECTIONS": tuple(
            (c.start, c.end)
            for c in (*conns.FACE_LANDMARKS_LEFT_EYE, *conns.FACE_LANDMARKS_RIGHT_EYE)
        ),
        "FACE_IRIS_CONNECTIONS": tuple(
            (c.start, c.end)
            for c in (*conns.FACE_LANDMARKS_LEFT_IRIS, *conns.FACE_LANDMARKS_RIGHT_IRIS)
        ),
        "FACE_EYEBROW_CONNECTIONS": tuple(
            (c.start, c.end)
            for c in (*conns.FACE_LANDMARKS_LEFT_EYEBROW, *conns.FACE_LANDMARKS_RIGHT_EYEBROW)
        ),
    }
    globals().update(resolved)
    return resolved[name]
