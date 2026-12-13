"""Utilidades ligeras de álgebra 3D (vectores, cuaterniones [x,y,z,w] y matrices 4x4)."""

from __future__ import annotations

import math

import numpy as np


def normalize(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normaliza un vector 3D evitando divisiones por cero."""
    arr = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < eps:
        return np.zeros_like(arr)
    return arr / norm


def smoothstep(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Rampa suave 0 -> 1 entre `low` y `high` (derivada nula en ambos extremos)."""
    t = np.clip((x - low) / max(1e-6, high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quat_identity() -> np.ndarray:
    """Cuaternión identidad en orden [x, y, z, w]."""
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        return quat_identity()
    return arr / norm


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Producto de Hamilton de dos cuaterniones [x, y, z, w]."""
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float32,
    )


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rota un vector 3D por el cuaternión unitario q ([x, y, z, w])."""
    qv = q[:3]
    qw = float(q[3])
    t = 2.0 * np.cross(qv, v)
    return (v + qw * t + np.cross(qv, t)).astype(np.float32)


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    ax = normalize(axis)
    if float(np.linalg.norm(ax)) < 1e-6:
        return quat_identity()
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(half)], dtype=np.float32)


def quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotación mínima que alinea la dirección unitaria u con v."""
    u_n = normalize(u)
    v_n = normalize(v)
    if float(np.linalg.norm(u_n)) < 1e-5 or float(np.linalg.norm(v_n)) < 1e-5:
        return quat_identity()

    dot = float(np.clip(np.dot(u_n, v_n), -1.0, 1.0))
    if dot > 0.9999:
        return quat_identity()
    if dot < -0.9999:
        ortho = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float32), u_n)
        if float(np.linalg.norm(ortho)) < 1e-3:
            ortho = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), u_n)
        return quat_from_axis_angle(ortho, math.pi)

    c = np.cross(u_n, v_n)
    q = np.array([c[0], c[1], c[2], 1.0 + dot], dtype=np.float32)
    return quat_normalize(q)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Interpolación esférica por el camino más corto entre q0 y q1."""
    t_c = float(np.clip(t, 0.0, 1.0))
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - t_c) * a + t_c * b)

    theta_0 = math.acos(min(1.0, dot))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * t_c
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return quat_normalize(s0 * a + s1 * b)


def quat_from_euler_xyz_deg(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Construye cuaternión desde ángulos intrínsecos/extrínsecos X(pitch)->Y(yaw)->Z(roll)."""
    qx = quat_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), math.radians(pitch_deg))
    qy = quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), math.radians(yaw_deg))
    qz = quat_from_axis_angle(np.array([0.0, 0.0, 1.0], dtype=np.float32), math.radians(roll_deg))
    return quat_mul(qz, quat_mul(qy, qx))


def mat4_trs(
    translation: np.ndarray | None = None,
    quat: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> np.ndarray:
    """Matriz 4x4 row-major (vector columna M @ v) desde T, R [x,y,z,w] y S."""
    m = np.eye(4, dtype=np.float32)
    if quat is not None:
        x, y, z, w = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        m[0, 0] = 1.0 - 2.0 * (yy + zz)
        m[0, 1] = 2.0 * (xy - wz)
        m[0, 2] = 2.0 * (xz + wy)
        m[1, 0] = 2.0 * (xy + wz)
        m[1, 1] = 1.0 - 2.0 * (xx + zz)
        m[1, 2] = 2.0 * (yz - wx)
        m[2, 0] = 2.0 * (xz - wy)
        m[2, 1] = 2.0 * (yz + wx)
        m[2, 2] = 1.0 - 2.0 * (xx + yy)

    if scale is not None:
        m[0, :3] *= float(scale[0])
        m[1, :3] *= float(scale[1])
        m[2, :3] *= float(scale[2])

    if translation is not None:
        m[:3, 3] = np.asarray(translation, dtype=np.float32)

    return m


def perspective_mat4(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Matriz de proyección en perspectiva OpenGL estándar."""
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    nf = 1.0 / (near - far)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(1e-4, aspect)
    m[1, 1] = f
    m[2, 2] = (far + near) * nf
    m[2, 3] = 2.0 * far * near * nf
    m[3, 2] = -1.0
    return m


def look_at_mat4(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Matriz de vista OpenGL mirando desde `eye` hacia `target`."""
    f = normalize(target - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m
