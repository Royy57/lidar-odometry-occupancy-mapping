"""Deterministic synthetic street scene scanned by a ray-cast spinning LiDAR.

The scene is flat ground plus axis-aligned boxes: buildings, parked vehicles,
poles and, optionally, one moving vehicle. Every beam is intersected with the
geometry, so scans contain real occlusion and sensor-centred ground rings. Those
rings matter: they are what makes point-to-point ICP underestimate motion.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .config import SyntheticConfig
from .scans import Scan
from .transforms import make_transform, rotation_from_yaw

# Matches the nuScenes LIDAR_TOP mounting: sensor x right, y forward, z up.
T_EGO_SENSOR = make_transform(rotation_from_yaw(-np.pi / 2), np.array([0.94, 0.0, 1.84]))
T_EGO_SENSOR.setflags(write=False)

SCAN_PERIOD_US = 50_000
MAX_SENSOR_RANGE_M = 80.0


def ray_directions(n_beams: int, n_azimuths: int) -> np.ndarray:
    """Unit ray directions in the sensor frame, elevations from -30 to +10 degrees."""
    elevation = np.radians(np.linspace(-30.0, 10.0, n_beams))[:, None]
    azimuth = (2 * np.pi * np.arange(n_azimuths) / n_azimuths)[None, :]
    return np.stack(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.broadcast_to(np.sin(elevation), (n_beams, n_azimuths)),
        ],
        axis=-1,
    ).reshape(-1, 3)


def cast_rays(origin: np.ndarray, directions: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Distance along each ray to the ground plane z=0 or the nearest box.

    ``boxes`` has shape (M, 2, 3) holding min and max corners. Misses are ``inf``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = 1.0 / directions
        ground = -origin[2] * inverse[:, 2]
        distance = np.where(directions[:, 2] < 0, ground, np.inf)
        for low, high in boxes:
            t1, t2 = (low - origin) * inverse, (high - origin) * inverse
            near = np.minimum(t1, t2).max(axis=1)
            far = np.maximum(t1, t2).min(axis=1)
            hit = (near <= far) & (near > 0)
            distance = np.where(hit & (near < distance), near, distance)
    return distance


class SyntheticWorld:
    """Scene geometry and ground-truth trajectory."""

    def __init__(self, config: SyntheticConfig, n_scans: int):
        self.config = config
        self.n_scans = n_scans
        self.static_boxes = self._build_static_boxes()
        self.poses = self._build_poses()

    def _build_static_boxes(self) -> np.ndarray:
        rng = np.random.default_rng(self.config.seed)
        length = self.n_scans * abs(self.config.step_m)
        x_start, x_end = -length - 60.0, length + 60.0
        boxes = []

        def add(x: float, y: float, size: tuple[float, float, float]) -> None:
            half = np.array([size[0], size[1]]) / 2
            boxes.append([[x - half[0], y - half[1], 0.0], [x + half[0], y + half[1], size[2]]])

        for side in (-1.0, 1.0):
            x = x_start
            while x < x_end:
                width, depth = rng.uniform(6, 14), rng.uniform(6, 10)
                setback = rng.uniform(11, 16)
                add(x + width / 2, side * (setback + depth / 2), (width, depth, rng.uniform(4, 12)))
                x += width + rng.uniform(2, 7)
            for x in np.arange(x_start, x_end, 12.0) + rng.uniform(0, 6):
                add(x, side * 8.5, (0.3, 0.3, 6.0))
            for x in np.arange(x_start, x_end, 15.0) + rng.uniform(0, 8):
                if rng.random() < 0.6:
                    add(x, side * 6.5, (4.5, 1.8, 1.6))
        return np.array(boxes)

    def _build_poses(self) -> np.ndarray:
        """Forward motion along a gently weaving heading, starting at the origin."""
        amplitude = np.radians(self.config.yaw_amplitude_deg)
        phase = 2 * np.pi * np.arange(self.n_scans) / self.config.yaw_period_scans
        yaw = amplitude * np.sin(phase)
        poses = np.empty((self.n_scans, 4, 4))
        position = np.zeros(3)
        for i in range(self.n_scans):
            if i:
                heading = (yaw[i - 1] + yaw[i]) / 2
                position = position + self.config.step_m * np.array(
                    [np.cos(heading), np.sin(heading), 0.0]
                )
            poses[i] = make_transform(rotation_from_yaw(yaw[i]), position)
        return poses

    def boxes_at(self, index: int) -> np.ndarray:
        if not self.config.moving_vehicle:
            return self.static_boxes
        # An oncoming vehicle in the left lane, closing at 8 m/s in the world frame.
        centre_x = 30.0 - 8.0 * index * SCAN_PERIOD_US * 1e-6
        moving = [[[centre_x - 2.2, 2.6, 0.0], [centre_x + 2.2, 4.4, 1.6]]]
        return np.concatenate([self.static_boxes, moving])


class SyntheticScanSource:
    """Yields scans of a :class:`SyntheticWorld` without exposing its poses."""

    name = "synthetic"

    def __init__(self, world: SyntheticWorld):
        self._world = world

    def __iter__(self) -> Iterator[Scan]:
        config = self._world.config
        directions = ray_directions(config.n_beams, config.n_azimuths)
        for index in range(self._world.n_scans):
            T_world_sensor = self._world.poses[index] @ T_EGO_SENSOR
            distance = cast_rays(
                T_world_sensor[:3, 3],
                directions @ T_world_sensor[:3, :3].T,
                self._world.boxes_at(index),
            )
            # A per-scan generator makes scan i independent of how many were read before it.
            rng = np.random.default_rng([config.seed, index])
            noisy = distance + rng.normal(0.0, config.range_noise_std_m, distance.shape)
            valid = distance < MAX_SENSOR_RANGE_M
            yield Scan(
                token=f"synthetic-{index:05d}",
                timestamp_us=index * SCAN_PERIOD_US,
                points_sensor=directions[valid] * noisy[valid, None],
                T_ego_sensor=T_EGO_SENSOR,
            )


class SyntheticReference:
    """Ground-truth poses of a :class:`SyntheticWorld`, for evaluation only."""

    def __init__(self, world: SyntheticWorld):
        self._world = world

    def pose(self, token: str) -> np.ndarray:
        return self._world.poses[int(token.rsplit("-", 1)[1])]
