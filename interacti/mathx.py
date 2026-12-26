"""Small quaternion / transform helpers. Quaternions are [w, x, y, z], unit length."""
from __future__ import annotations

import numpy as np


def vec(v) -> np.ndarray:
    return np.array(v, dtype=float)


def quat_normalize(q) -> np.ndarray:
    q = vec(q)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0, 0, 0])


def quat_mul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(m) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    k = np.array([
        [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
        [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
        [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
        [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]],
    ]) / 3.0
    _, v = np.linalg.eigh(k)
    q = v[[3, 0, 1, 2], -1]
    return -q if q[0] < 0 else q


def quat_rotate(q, v) -> np.ndarray:
    return quat_to_mat(q) @ vec(v)


def quat_axis_angle(axis, radians: float) -> np.ndarray:
    a = vec(axis)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.array([1.0, 0, 0, 0])
    a = a / n * np.sin(radians / 2)
    return np.array([np.cos(radians / 2), *a])


def quat_from_z(axis) -> np.ndarray:
    """Shortest rotation taking +Z onto ``axis``."""
    a = vec(axis)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.array([1.0, 0, 0, 0])
    a = a / n
    if a[2] < -0.999999:
        return np.array([0.0, 1, 0, 0])
    return quat_normalize([1 + a[2], -a[1], a[0], 0])


def quat_to_euler(q) -> np.ndarray:
    """Intrinsic XYZ Euler angles in degrees (R = Rx Ry Rz)."""
    m = quat_to_mat(q)
    y = np.arcsin(np.clip(m[0, 2], -1, 1))
    if abs(m[0, 2]) < 0.999999:
        x, z = np.arctan2(-m[1, 2], m[2, 2]), np.arctan2(-m[0, 1], m[0, 0])
    else:
        x, z = np.arctan2(m[2, 1], m[1, 1]), 0.0
    return np.degrees([x, y, z])


def euler_to_quat(deg) -> np.ndarray:
    x, y, z = np.radians(deg)
    return quat_mul(quat_mul(quat_axis_angle([1, 0, 0], x), quat_axis_angle([0, 1, 0], y)),
                    quat_axis_angle([0, 0, 1], z))


def compose(pa, qa, pb, qb):
    """Transform b (expressed in frame a) into a's parent frame."""
    return vec(pa) + quat_rotate(qa, pb), quat_normalize(quat_mul(qa, qb))


def relative(pa, qa, pb, qb):
    """Express world transform b in frame a."""
    qi = quat_conj(qa)
    return quat_rotate(qi, vec(pb) - vec(pa)), quat_normalize(quat_mul(qi, qb))


def matrix(p, q, scale=(1, 1, 1)) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q) * vec(scale)
    m[:3, 3] = p
    return m
