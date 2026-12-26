"""Sparse point map of the vehicle's surroundings, the target for scan-to-map ICP."""

from __future__ import annotations

import numpy as np


class LocalMap:
    """World-frame points around the vehicle, at most one per voxel.

    The first point seen in a voxel stays. Averaging in later points would let small
    pose errors move the map, and the trajectory with it. Points farther from the
    vehicle than ``radius`` are dropped, which bounds memory on long runs.
    """

    def __init__(self, radius: float, voxel_size: float):
        self._radius = radius
        self._voxel_size = voxel_size
        self.points = np.empty((0, 3))

    def add(self, points_world: np.ndarray, centre: np.ndarray) -> None:
        points = np.concatenate([self.points, points_world])
        offset = points[:, :2] - centre[:2]
        points = points[np.hypot(offset[:, 0], offset[:, 1]) <= self._radius]
        # Pack the three voxel indices into one integer, 21 bits each.
        index = np.floor(points / self._voxel_size).astype(np.int64) + (1 << 20)
        key = (index[:, 0] << 42) | (index[:, 1] << 21) | index[:, 2]
        _, first = np.unique(key, return_index=True)
        self.points = points[np.sort(first)]
