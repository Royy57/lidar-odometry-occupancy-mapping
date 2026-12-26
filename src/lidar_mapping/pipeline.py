"""Runs odometry and mapping over a scan stream, one scan at a time."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from itertools import islice

import numpy as np

from .config import Config
from .errors import DataError, MapBoundsError
from .occupancy import OccupancyGrid, select_rays
from .odometry import FrameToFrameOdometry
from .preprocessing import PreparedScan, prepare_scan
from .registration import Registration
from .scans import ScanSource


class Status(str, Enum):
    COMPLETED = "completed"
    DATA_ERROR = "data_error"
    REGISTRATION_REJECTED = "registration_rejected"
    LEFT_MAP = "left_map"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class ScanRecord:
    """What is kept per scan; the points themselves are discarded."""

    token: str
    timestamp_us: int
    raw_points: int
    nonfinite_points: int
    registration_points: int
    mapping_points: int
    registration: Registration | None
    T_world_ego: np.ndarray | None
    mapped: bool
    rejection: str | None
    seconds: dict[str, float]


@dataclass
class RunResult:
    grid: OccupancyGrid
    records: list[ScanRecord] = field(default_factory=list)
    status: Status = Status.COMPLETED
    reason: str | None = None
    wall_seconds: float = 0.0

    @property
    def accepted(self) -> list[ScanRecord]:
        return [r for r in self.records if r.T_world_ego is not None]

    @property
    def poses(self) -> np.ndarray:
        return np.array([r.T_world_ego for r in self.accepted]).reshape(-1, 4, 4)


def run(
    source: ScanSource,
    config: Config,
    max_scans: int | None = None,
    on_mapped: Callable[[PreparedScan, np.ndarray, OccupancyGrid], None] | None = None,
) -> RunResult:
    """Process scans until the source ends, the limit is reached or a check fails.

    Expected failures do not raise: they end the run with a status, a reason and
    everything computed so far. ``on_mapped`` sees each mapped scan with its pose and
    the updated grid, before the points are discarded.
    """
    result = RunResult(OccupancyGrid(config.mapping))
    odometry = FrameToFrameOdometry(config.registration)
    scans = islice(iter(source), max_scans)
    start = time.perf_counter()
    try:
        while result.status is Status.COMPLETED:
            clock = _Clock()
            scan = next(scans, None)
            clock.lap("load")
            if scan is None:
                break
            prepared = prepare_scan(scan, config.preprocessing)
            clock.lap("preprocess")
            step = odometry.update(prepared.registration_points)
            clock.lap("register")
            mapped = False
            if step.T_world_ego is None:
                result.status, result.reason = Status.REGISTRATION_REJECTED, step.rejection
            else:
                rays = select_rays(prepared.mapping_points, prepared.sensor_origin, config.mapping)
                try:
                    result.grid.integrate(rays, step.T_world_ego)
                    mapped = True
                except MapBoundsError as exc:
                    result.status, result.reason = Status.LEFT_MAP, str(exc)
                clock.lap("map")
                if mapped and on_mapped is not None:
                    on_mapped(prepared, step.T_world_ego, result.grid)
            result.records.append(
                ScanRecord(
                    token=scan.token,
                    timestamp_us=scan.timestamp_us,
                    raw_points=prepared.raw_count,
                    nonfinite_points=prepared.nonfinite_count,
                    registration_points=len(prepared.registration_points),
                    mapping_points=len(prepared.mapping_points),
                    registration=step.registration,
                    T_world_ego=step.T_world_ego,
                    mapped=mapped,
                    rejection=step.rejection,
                    seconds=clock.laps,
                )
            )
    except DataError as exc:
        result.status, result.reason = Status.DATA_ERROR, str(exc)
    except KeyboardInterrupt:
        result.status, result.reason = Status.INTERRUPTED, "interrupted by the user"
    if result.status is Status.COMPLETED and not result.records:
        result.status, result.reason = Status.DATA_ERROR, "the source contained no scans"
    result.wall_seconds = time.perf_counter() - start
    return result


class _Clock:
    def __init__(self) -> None:
        self.laps: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.laps[name] = now - self._last
        self._last = now
