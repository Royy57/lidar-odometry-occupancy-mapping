"""Turns a raw scan into separate ego-frame point sets for registration and mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .config import PreprocessingConfig
from .scans import Scan
from .transforms import apply_transform


@dataclass(frozen=True)
class PreparedScan:
    registration_points: np.ndarray
    """Downsampled and capped ego-frame points for ICP."""
    mapping_points: np.ndarray
    """All in-range ego-frame points at full density."""
    sensor_origin: np.ndarray
    """LiDAR origin in ego coordinates, where rays start."""
    raw_count: int
    nonfinite_count: int


def prepare_scan(scan: Scan, config: PreprocessingConfig) -> PreparedScan:
    """Drop unusable points, transform to the ego frame and thin the ICP input."""
    points = scan.points_sensor
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    horizontal_range = np.hypot(points[:, 0], points[:, 1])
    in_range = (horizontal_range >= config.min_range_m) & (horizontal_range <= config.max_range_m)
    points_ego = apply_transform(scan.T_ego_sensor, points[in_range])

    candidates = points_ego
    if config.registration_min_height_m is not None:
        candidates = points_ego[points_ego[:, 2] >= config.registration_min_height_m]
    return PreparedScan(
        registration_points=downsample(
            candidates, config.voxel_size_m, config.max_registration_points, config.sampling_seed
        ),
        mapping_points=points_ego,
        sensor_origin=scan.T_ego_sensor[:3, 3].copy(),
        raw_count=len(finite),
        nonfinite_count=int(np.count_nonzero(~finite)),
    )


def downsample(points: np.ndarray, voxel_size: float, limit: int, seed: int) -> np.ndarray:
    """Average points per voxel, then keep a seeded random subset of at most ``limit``."""
    if len(points) == 0:
        return points
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    reduced = np.asarray(cloud.voxel_down_sample(voxel_size).points).copy()
    if len(reduced) > limit:
        keep = np.random.default_rng(seed).choice(len(reduced), size=limit, replace=False)
        reduced = reduced[np.sort(keep)]
    return reduced
