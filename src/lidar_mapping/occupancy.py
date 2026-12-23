"""Log-odds occupancy grid updated by Bresenham ray tracing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MappingConfig
from .errors import MapBoundsError
from .transforms import apply_transform


@dataclass(frozen=True)
class ScanRays:
    """Endpoints of the rays one scan contributes, in ego coordinates."""

    origin: np.ndarray
    endpoints: np.ndarray


def select_rays(points: np.ndarray, sensor_origin: np.ndarray, config: MappingConfig) -> ScanRays:
    """Keep the nearest obstacle-height return in each azimuth bin.

    Azimuth and range are measured horizontally from the sensor, where the rays
    start. Bins without a return yield no ray, so they never clear any space.
    """
    height = points[:, 2]
    points = points[(height >= config.min_height_m) & (height <= config.max_height_m)]
    offset = points[:, :2] - sensor_origin[:2]
    horizontal_range = np.hypot(offset[:, 0], offset[:, 1])
    azimuth = np.degrees(np.arctan2(offset[:, 1], offset[:, 0])) % 360.0
    n_bins = round(360.0 / config.azimuth_bin_deg)
    # The modulo guards against azimuths that round up to exactly 360 degrees.
    bins = np.floor(azimuth / config.azimuth_bin_deg).astype(np.int64) % n_bins
    order = np.lexsort((horizontal_range, bins))
    _, first = np.unique(bins[order], return_index=True)
    return ScanRays(sensor_origin, points[order[first]])


def bresenham_line(row0: int, col0: int, row1: int, col1: int) -> list[tuple[int, int]]:
    """Integer Bresenham line from start to end, both included.

    This is the readable reference; :func:`bresenham_rays` gives identical cells
    for many rays at once and is what the map uses.
    """
    d_row, d_col = abs(row1 - row0), abs(col1 - col0)
    step_row, step_col = (1 if row1 >= row0 else -1), (1 if col1 >= col0 else -1)
    steep = d_row > d_col
    major, minor = (d_row, d_col) if steep else (d_col, d_row)
    error = 2 * minor - major
    row, col = row0, col0
    cells = [(row, col)]
    for _ in range(major):
        if error >= 0:
            row, col = (row, col + step_col) if steep else (row + step_row, col)
            error -= 2 * major
        row, col = (row + step_row, col) if steep else (row, col + step_col)
        error += 2 * minor
        cells.append((row, col))
    return cells


def bresenham_rays(start: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Cells of the Bresenham lines from one (row, col) start to each of M ends.

    After ``i`` steps along its major axis, Bresenham's error recurrence has moved
    ``floor((2*i*minor + major) / (2*major))`` cells along the minor axis. That
    closed form uses only integers and vectorises over all rays. The returned
    (K, 2) array lists rays one after another and repeats cells shared by rays.
    """
    delta = ends - start
    extent = np.abs(delta)
    major = extent.max(axis=1)
    counts = major + 1
    ray = np.repeat(np.arange(len(ends)), counts)
    first = np.cumsum(counts) - counts
    step = np.arange(counts.sum()) - first[ray]
    # For the major axis the formula reduces to `step`, so one expression covers both.
    divisor = 2 * np.maximum(major, 1)[ray, None]
    moved = (2 * step[:, None] * extent[ray] + major[ray, None]) // divisor
    return start + np.sign(delta)[ray] * moved


class OccupancyGrid:
    """Fixed square map centred on the world origin.

    Row grows with y and column with x. Cell (r, c) covers the half-open square
    ``[ymin + r*res, ymin + (r+1)*res) x [xmin + c*res, xmin + (c+1)*res)``.
    """

    def __init__(self, config: MappingConfig):
        self.config = config
        self.resolution = config.resolution_m
        self.n_cells = round(config.size_m / config.resolution_m)
        self.minimum = -config.size_m / 2
        self.log_odds = np.zeros((self.n_cells, self.n_cells), dtype=np.float32)
        self.observed = np.zeros((self.n_cells, self.n_cells), dtype=bool)
        self._hit_update = np.float32(np.log(config.p_hit / (1 - config.p_hit)))
        self._free_update = np.float32(np.log(config.p_free / (1 - config.p_free)))

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(xmin, xmax, ymin, ymax) in metres."""
        return (self.minimum, -self.minimum, self.minimum, -self.minimum)

    def cells_of(self, xy: np.ndarray) -> np.ndarray:
        """(row, col) of each (x, y); values outside [0, n_cells) are off the map."""
        return np.floor((xy[:, ::-1] - self.minimum) / self.resolution).astype(np.int64)

    def contains(self, cells: np.ndarray) -> np.ndarray:
        return ((cells >= 0) & (cells < self.n_cells)).all(axis=1)

    def integrate(self, rays: ScanRays, T_world_ego: np.ndarray) -> None:
        """Update every cell touched by one scan exactly once."""
        origin = apply_transform(T_world_ego, rays.origin[None])[:, :2]
        start = self.cells_of(origin)
        if not self.contains(start)[0]:
            raise MapBoundsError(
                f"sensor at x={origin[0, 0]:.1f} m, y={origin[0, 1]:.1f} m left the "
                f"{self.config.size_m:g} m map; increase mapping.size_m to continue"
            )
        endpoints = apply_transform(T_world_ego, rays.endpoints)[:, :2]
        end_cells = self.cells_of(endpoints)
        inside = self.contains(end_cells)
        hits = end_cells[inside]

        # Rays that leave the map are cut at its edge. The cut end is free, not a hit.
        clipped = self.cells_of(self._clip(origin[0], endpoints[~inside]))
        clipped = np.clip(clipped, 0, self.n_cells - 1)
        crossed = bresenham_rays(start[0], np.concatenate([hits, clipped]))

        is_hit = np.zeros_like(self.observed)
        is_hit[hits[:, 0], hits[:, 1]] = True
        is_free = np.zeros_like(self.observed)
        is_free[crossed[:, 0], crossed[:, 1]] = True
        is_free &= ~is_hit

        self.log_odds[is_hit] += self._hit_update
        self.log_odds[is_free] += self._free_update
        limit = self.config.log_odds_limit
        np.clip(self.log_odds, -limit, limit, out=self.log_odds)
        self.observed |= is_hit | is_free

    def _clip(self, origin: np.ndarray, endpoints: np.ndarray) -> np.ndarray:
        """Shorten rays from an in-map origin so that they end on the map boundary."""
        direction = endpoints - origin
        with np.errstate(divide="ignore", invalid="ignore"):
            to_edge = np.where(
                direction > 0,
                (-self.minimum - origin) / direction,
                np.where(direction < 0, (self.minimum - origin) / direction, np.inf),
            )
        return origin + np.minimum(to_edge.min(axis=1), 1.0)[:, None] * direction

    def probability(self) -> np.ndarray:
        """Occupancy probability; 0.5 wherever nothing was observed."""
        return 1.0 / (1.0 + np.exp(-self.log_odds))
