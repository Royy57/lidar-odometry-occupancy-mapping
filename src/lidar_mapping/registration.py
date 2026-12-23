"""Pairwise point-to-point ICP and the checks that decide whether to trust it."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .config import RegistrationConfig
from .transforms import is_rigid


@dataclass(frozen=True)
class Registration:
    T_prev_cur: np.ndarray
    """Maps current ego coordinates into the previous ego frame."""
    fitness: float
    """Fraction of source points with a target point within the correspondence distance."""
    rmse_m: float
    """Root mean square distance over those correspondences."""
    n_correspondences: int
    elapsed_s: float


def register(current: np.ndarray, previous: np.ndarray, config: RegistrationConfig) -> Registration:
    """Align the current scan (source) to the previous one (target), starting at identity."""
    pipeline = o3d.pipelines.registration
    start = time.perf_counter()
    result = pipeline.registration_icp(
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(current)),
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(previous)),
        config.max_correspondence_distance_m,
        np.eye(4),
        pipeline.TransformationEstimationPointToPoint(),
        pipeline.ICPConvergenceCriteria(
            relative_fitness=config.relative_fitness,
            relative_rmse=config.relative_rmse,
            max_iteration=config.max_iterations,
        ),
    )
    return Registration(
        T_prev_cur=np.array(result.transformation),
        fitness=float(result.fitness),
        rmse_m=float(result.inlier_rmse),
        n_correspondences=len(result.correspondence_set),
        elapsed_s=time.perf_counter() - start,
    )


def rejection_reason(result: Registration, config: RegistrationConfig) -> str | None:
    """Explain why a registration is unusable, or return None if it passes."""
    if result.n_correspondences == 0:
        return "no correspondences"
    if not is_rigid(result.T_prev_cur):
        return "result is not a valid rigid transform"
    if not result.fitness >= config.min_fitness:
        return f"fitness {result.fitness:.3f} below {config.min_fitness}"
    if not result.rmse_m <= config.max_rmse_m:
        return f"inlier RMSE {result.rmse_m:.3f} m above {config.max_rmse_m} m"
    return None
