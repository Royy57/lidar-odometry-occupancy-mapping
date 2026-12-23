"""The scan type exchanged between data sources and the estimator."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Scan:
    """One LiDAR sweep in its own sensor frame.

    There is deliberately no pose here. Reference poses live behind
    :class:`ReferenceSource`, so the estimator cannot read them by accident.
    """

    token: str
    timestamp_us: int
    points_sensor: np.ndarray
    """(N, 3) XYZ coordinates in metres, in the sensor frame."""
    T_ego_sensor: np.ndarray
    """Extrinsic calibration."""


class ScanSource(Protocol):
    """Lazily yields scans in time order, one in memory at a time."""

    name: str

    def __iter__(self) -> Iterator[Scan]: ...


class ReferenceSource(Protocol):
    """Reference ego poses, for evaluation only."""

    def pose(self, token: str) -> np.ndarray:
        """Return ``T_global_ego`` for the scan with this token."""
        ...
