"""LiDAR odometry: chains accepted registrations into world poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RegistrationConfig
from .local_map import LocalMap
from .registration import Registration, register, rejection_reason
from .transforms import apply_transform, compose, invert_transform


@dataclass(frozen=True)
class OdometryStep:
    T_world_ego: np.ndarray | None
    """Pose of the current scan, or None if the scan was rejected."""
    registration: Registration | None
    """None for the first scan and for scans with too few points to try."""
    rejection: str | None = None


class LidarOdometry:
    """Aligns each scan to a local map, or to the previous scan if no map is configured.

    Both targets are expressed in the previous ego frame, so ICP starts at the identity
    and returns ``T_prev_cur`` either way. The world is the first ego frame.
    """

    def __init__(self, config: RegistrationConfig):
        self._config = config
        self._pose = np.eye(4)
        self._target: np.ndarray | None = None
        """Previous scan in its own ego frame, or local map points in the world frame."""
        self._map = None
        if config.local_map_radius_m is not None:
            self._map = LocalMap(config.local_map_radius_m, config.local_map_voxel_m)

    def update(self, points: np.ndarray) -> OdometryStep:
        """Process the next scan. A rejected scan leaves the state unchanged."""
        if len(points) < self._config.min_points:
            return OdometryStep(
                None,
                None,
                f"insufficient geometry: {len(points)} points, need {self._config.min_points}",
            )
        registration = None
        if self._target is not None:
            target = self._target
            if self._map is not None:
                target = apply_transform(invert_transform(self._pose), target)
            registration = register(points, target, self._config)
            reason = rejection_reason(registration, self._config)
            if reason is not None:
                return OdometryStep(None, registration, reason)
            self._pose = compose(self._pose, registration.T_prev_cur)
        if self._map is None:
            self._target = points
        else:
            self._map.add(apply_transform(self._pose, points), self._pose[:3, 3])
            self._target = self._map.points
        return OdometryStep(self._pose.copy(), registration)
