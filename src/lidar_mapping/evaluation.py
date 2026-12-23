"""Compares an estimated trajectory with reference poses after a run has finished."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .transforms import invert_transform, rotation_angle, yaw_of

MOVING_THRESHOLD_M = 0.05
"""Reference steps shorter than this are ignored when checking motion direction."""


def reference_in_world(T_global_ego: Sequence[np.ndarray]) -> np.ndarray:
    """Express global reference poses relative to the first one, like the estimate."""
    poses = np.asarray(T_global_ego)
    return invert_transform(poses[0]) @ poses


def relative_motions(poses: np.ndarray) -> np.ndarray:
    """T_prev_cur for each consecutive pair of poses."""
    return np.array(
        [invert_transform(a) @ b for a, b in zip(poses[:-1], poses[1:], strict=True)]
    ).reshape(-1, 4, 4)


def evaluate(estimate: np.ndarray, reference: np.ndarray) -> dict[str, float | int | None]:
    """Absolute and per-step errors between two pose sequences in the same world frame.

    Both start at identity, so no alignment is fitted: errors include all drift.
    """
    if len(estimate) != len(reference) or len(estimate) < 2:
        raise ValueError("evaluation needs two equally long trajectories of at least two poses")
    position_error = np.linalg.norm(estimate[:, :3, 3] - reference[:, :3, 3], axis=1)
    heading_error = [
        np.degrees(rotation_angle(invert_transform(r) @ e))
        for e, r in zip(estimate, reference, strict=True)
    ]
    steps, true_steps = relative_motions(estimate), relative_motions(reference)
    step_errors = [invert_transform(r) @ e for e, r in zip(steps, true_steps, strict=True)]
    step_translation = np.array([np.linalg.norm(T[:3, 3]) for T in step_errors])
    step_rotation = np.degrees([rotation_angle(T) for T in step_errors])
    lengths, true_lengths = (np.linalg.norm(s[:, :3, 3], axis=1) for s in (steps, true_steps))
    path, true_path = float(lengths.sum()), float(true_lengths.sum())
    moving = np.abs(true_steps[:, 0, 3]) > MOVING_THRESHOLD_M
    same_direction = np.sign(steps[moving, 0, 3]) == np.sign(true_steps[moving, 0, 3])
    travelled = true_path > MOVING_THRESHOLD_M
    return {
        "n_poses": len(estimate),
        "reference_path_m": true_path,
        "estimated_path_m": path,
        "path_length_ratio": path / true_path if travelled else None,
        "position_error_rmse_m": _rms(position_error),
        "position_error_max_m": float(position_error.max()),
        "final_position_error_m": float(position_error[-1]),
        # The map uses only x, y and heading, so their error is also given on its own.
        "final_horizontal_error_m": float(np.hypot(*(estimate[-1] - reference[-1])[:2, 3])),
        "final_heading_error_deg": float(
            np.degrees(yaw_of(invert_transform(reference[-1]) @ estimate[-1]))
        ),
        "final_drift_percent": 100 * float(position_error[-1]) / true_path if travelled else None,
        "final_rotation_error_deg": float(heading_error[-1]),
        "step_translation_error_rmse_m": _rms(step_translation),
        "step_rotation_error_rmse_deg": _rms(step_rotation),
        # What an estimator that always reports "no motion" would score.
        "zero_motion_step_error_rmse_m": _rms(true_lengths),
        "direction_agreement": float(same_direction.mean()) if moving.any() else None,
    }


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))
