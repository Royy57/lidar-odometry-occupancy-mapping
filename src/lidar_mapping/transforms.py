"""Rigid transforms on homogeneous column vectors.

``T_A_B`` maps coordinates expressed in frame B into frame A, so
``p_A = T_A_B @ p_B`` and ``T_A_C = T_A_B @ T_B_C``. Point arrays are stored one
point per row, shape (N, 3); :func:`apply_transform` handles the transposition.
"""

from __future__ import annotations

import numpy as np

RIGID_TOLERANCE = 1e-6


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 transform from a 3x3 rotation and a translation."""
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def rotation_from_yaw(yaw: float) -> np.ndarray:
    """Rotation about +z; positive yaw turns x towards y (a left turn)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_from_quaternion(wxyz: np.ndarray) -> np.ndarray:
    """Rotation matrix from a scalar-first quaternion, the nuScenes convention."""
    q = np.asarray(wxyz, dtype=float)
    norm = np.linalg.norm(q) if q.shape == (4,) else 0.0
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError(f"not a valid (w, x, y, z) quaternion: {wxyz}")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def is_rigid(transform: np.ndarray, tolerance: float = RIGID_TOLERANCE) -> bool:
    """True for a finite 4x4 matrix with a proper rotation and a [0 0 0 1] last row."""
    T = np.asarray(transform)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False
    R = T[:3, :3]
    return bool(
        np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], rtol=0, atol=tolerance)
        and np.allclose(R.T @ R, np.eye(3), rtol=0, atol=tolerance)
        and np.linalg.det(R) > 0
    )


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a rigid transform."""
    R = transform[:3, :3]
    return make_transform(R.T, -R.T @ transform[:3, 3])


def compose(T_a_b: np.ndarray, T_b_c: np.ndarray) -> np.ndarray:
    """Return ``T_a_c`` with its rotation projected back onto SO(3).

    The projection stops rounding error from accumulating over long pose chains.
    """
    T = T_a_b @ T_b_c
    U, _, Vt = np.linalg.svd(T[:3, :3])
    U[:, 2] *= np.sign(np.linalg.det(U @ Vt))
    return make_transform(U @ Vt, T[:3, 3])


def apply_transform(T_a_b: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """Map an (N, 3) array of points from frame B into frame A."""
    return points_b @ T_a_b[:3, :3].T + T_a_b[:3, 3]


def yaw_of(transform: np.ndarray) -> float:
    """Heading of the x axis in the xy plane, in radians."""
    return float(np.arctan2(transform[1, 0], transform[0, 0]))


def rotation_angle(transform: np.ndarray) -> float:
    """Total rotation angle in [0, pi], accurate for very small rotations."""
    R = transform[:3, :3]
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.arctan2(np.linalg.norm(axis), np.trace(R) - 1.0))
