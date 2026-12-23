"""Frame-to-frame odometry: chains accepted registrations into world poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RegistrationConfig
from .registration import Registration, register, rejection_reason
from .transforms import compose


@dataclass(frozen=True)
class OdometryStep:
    T_world_ego: np.ndarray | None
    """Pose of the current scan, or None if the scan was rejected."""
    registration: Registration | None
    """None for the first scan and for scans with too few points to try."""
    rejection: str | None = None


class FrameToFrameOdometry:
    """Keeps one previous scan and the current pose. The world is the first ego frame."""

    def __init__(self, config: RegistrationConfig):
        self._config = config
        self._previous: np.ndarray | None = None
        self._pose = np.eye(4)

    def update(self, points: np.ndarray) -> OdometryStep:
        """Process the next scan. A rejected scan leaves the state unchanged."""
        if len(points) < self._config.min_points:
            return OdometryStep(
                None,
                None,
                f"insufficient geometry: {len(points)} points, need {self._config.min_points}",
            )
        registration = None
        if self._previous is not None:
            registration = register(points, self._previous, self._config)
            reason = rejection_reason(registration, self._config)
            if reason is not None:
                return OdometryStep(None, registration, reason)
            self._pose = compose(self._pose, registration.T_prev_cur)
        self._previous = points
        return OdometryStep(self._pose.copy(), registration)
