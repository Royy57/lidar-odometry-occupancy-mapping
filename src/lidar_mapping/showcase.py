"""Presentation figures for one nuScenes scene: two animations and a bird's-eye view."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Config
from .errors import ConfigError, DataError
from .evaluation import reference_in_world
from .nuscenes_source import NuScenesReference, NuScenesScanSource, nearest_camera_images
from .occupancy import OccupancyGrid
from .pipeline import RunResult, Status, run
from .plotting import ESTIMATE, INK, MUTED, REFERENCE
from .preprocessing import PreparedScan
from .transforms import apply_transform

SCANS_PER_FRAME = 7
FRAME_MS = 130
LAST_FRAME_MS = 2500
MAP_PX = 560
CAMERA_PX = (480, 270)
MARGIN = 16
HEIGHT_PIXEL_M = 0.1
HEIGHT_LIMIT_M = 6.0
"""Heights at or above this share the brightest colour in the bird's-eye view."""


class _Recorder:
    """Keeps what the figures need from a run: map snapshots and a height image."""

    def __init__(self, config: Config):
        self.snapshots: list[np.ndarray] = []
        self.frame_scans: list[int] = []
        self._half = config.mapping.size_m / 2
        pixels = int(np.ceil(config.mapping.size_m / HEIGHT_PIXEL_M))
        self.height = np.full((pixels, pixels), -np.inf, dtype=np.float32)
        self._count = 0

    def __call__(self, scan: PreparedScan, T_world_ego: np.ndarray, grid: OccupancyGrid) -> None:
        if self._count % SCANS_PER_FRAME == 0:
            self.snapshots.append((255 * (1 - grid.probability())).astype(np.uint8))
            self.frame_scans.append(self._count)
        self._count += 1
        # Height above each scan's own ground, so vertical drift does not tint the image.
        xy = apply_transform(T_world_ego, scan.mapping_points)[:, :2]
        cells = np.floor((xy[:, ::-1] + self._half) / HEIGHT_PIXEL_M).astype(np.int64)
        inside = ((cells >= 0) & (cells < len(self.height))).all(axis=1)
        row, col = cells[inside].T
        np.maximum.at(self.height, (row, col), scan.mapping_points[inside, 2])


@dataclasses.dataclass(frozen=True)
class _View:
    """Square world window drawn into a square image, y pointing up."""

    xmin: float
    ymin: float
    size: float
    pixels: int

    def to_pixels(self, xy: np.ndarray) -> list[tuple[float, float]]:
        scale = self.pixels / self.size
        return [((x - self.xmin) * scale, self.pixels - (y - self.ymin) * scale) for x, y in xy]

    def crop(self, values: np.ndarray, half: float, cell: float, fill: int) -> Image.Image:
        """Cut this window out of a map centred on the origin; outside it is ``fill``."""
        n = round(self.size / cell)
        row, col = round((self.ymin + half) / cell), round((self.xmin + half) / cell)
        window = np.full((n, n, *values.shape[2:]), fill, dtype=np.uint8)
        r0, c0 = max(row, 0), max(col, 0)
        part = values[r0 : row + n, c0 : col + n]
        window[r0 - row : r0 - row + len(part), c0 - col : c0 - col + part.shape[1]] = part
        image = Image.fromarray(window[::-1])
        return image.resize((self.pixels, self.pixels), Image.Resampling.BOX).convert("RGB")


def write_showcase(
    directory: Path, dataset: Any, source: NuScenesScanSource, config: Config, limit: int | None
) -> list[Path]:
    """Run the scene with three odometry variants and draw the figures."""
    if config.registration.local_map_radius_m is None:
        raise ConfigError("showcase compares against the local map; set local_map_radius_m")
    scan_to_scan = dataclasses.replace(
        config, registration=dataclasses.replace(config.registration, local_map_radius_m=None)
    )
    all_points = dataclasses.replace(
        scan_to_scan,
        preprocessing=dataclasses.replace(config.preprocessing, registration_min_height_m=None),
    )
    result, recorder = _record(source, config, limit)
    reference = NuScenesReference(dataset)
    truth = reference_in_world([reference.pose(r.token) for r in result.accepted])
    cameras = nearest_camera_images(
        dataset, source.scene, [result.records[i].timestamp_us for i in recorder.frame_scans]
    )
    label = f"nuScenes {source.scene['name']}"

    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / n for n in ("mapping.gif", "birds_eye.png", "comparison.gif")]
    _save_gif(paths[0], _mapping_frames(result, recorder, cameras, label))
    _birds_eye(result, recorder, label).save(paths[1], optimize=True)
    _save_gif(
        paths[2],
        _comparison_frames(
            [
                ("1. Scan to scan, all points", *_record(source, all_points, limit)),
                ("2. Ground points left out", *_record(source, scan_to_scan, limit)),
                ("3. Scan to local map", result, recorder),
            ],
            truth,
        ),
    )
    return paths


def _record(
    source: NuScenesScanSource, config: Config, limit: int | None
) -> tuple[RunResult, _Recorder]:
    recorder = _Recorder(config)
    result = run(source, config, limit, recorder)
    if result.status is not Status.COMPLETED:
        raise DataError(f"showcase needs a complete run, but it stopped: {result.reason}")
    return result, recorder


def _mapping_frames(
    result: RunResult, recorder: _Recorder, cameras: Sequence[Path], label: str
) -> list[Image.Image]:
    view = _view_of([result], MAP_PX)
    travelled = _travelled(result.poses)
    start = result.records[0].timestamp_us
    frames = []
    for snapshot, scan, camera in zip(
        recorder.snapshots, recorder.frame_scans, cameras, strict=True
    ):
        frame = Image.new("RGB", (3 * MARGIN + MAP_PX + CAMERA_PX[0], 2 * MARGIN + MAP_PX), "white")
        frame.paste(_map_panel(view, result, snapshot, scan), (MARGIN, MARGIN))
        left = 2 * MARGIN + MAP_PX
        with Image.open(camera) as image:
            frame.paste(image.convert("RGB").resize(CAMERA_PX), (left, MARGIN))
        draw = ImageDraw.Draw(frame)
        top = 2 * MARGIN + CAMERA_PX[1]
        seconds = (result.records[scan].timestamp_us - start) * 1e-6
        draw.text((left, top), "LiDAR odometry and mapping", INK, _font(24, bold=True))
        draw.text((left, top + 34), f"{label}, front camera above", MUTED, _font(15))
        for i, (value, name) in enumerate(
            [
                (f"{seconds:.1f} s", "time"),
                (f"{travelled[scan]:.0f} m", "estimated distance"),
                (f"{scan + 1}", "scans"),
            ]
        ):
            x = left + (0, 140, 330)[i]
            draw.text((x, top + 80), value, ESTIMATE, _font(30, bold=True))
            draw.text((x, top + 118), name, MUTED, _font(15))
        _legend(draw, (left, top + 176))
        frames.append(frame)
    return frames


def _comparison_frames(
    runs: list[tuple[str, RunResult, _Recorder]], truth: np.ndarray
) -> list[Image.Image]:
    pixels, header = 400, 64
    view = _view_of([result for _, result, _ in runs], pixels)
    true_distance = _travelled(truth)
    distances = [_travelled(result.poses) for _, result, _ in runs]
    frames = []
    for i, scan in enumerate(runs[0][2].frame_scans):
        frame = Image.new(
            "RGB",
            ((len(runs) + 1) * MARGIN + len(runs) * pixels, header + pixels + MARGIN),
            "white",
        )
        draw = ImageDraw.Draw(frame)
        for j, (title, result, recorder) in enumerate(runs):
            left = MARGIN + j * (pixels + MARGIN)
            draw.text((left, 8), title, INK, _font(20, bold=True))
            estimated = f"{distances[j][scan]:.0f} m estimated"
            driven = f"{true_distance[scan]:.0f} m driven (reference)"
            draw.text((left, 36), estimated, ESTIMATE, _font(15, bold=True))
            draw.text((left + 160, 36), driven, REFERENCE, _font(15, bold=True))
            panel = _map_panel(view, result, recorder.snapshots[i], scan, truth)
            frame.paste(panel, (left, header))
        frames.append(frame)
    return frames


def _map_panel(
    view: _View,
    result: RunResult,
    snapshot: np.ndarray,
    scan: int,
    truth: np.ndarray | None = None,
) -> Image.Image:
    grid = result.grid
    image = view.crop(snapshot, -grid.minimum, grid.resolution, fill=127)
    draw = ImageDraw.Draw(image)
    if truth is not None:
        _path(draw, view, truth[: scan + 1], REFERENCE)
    _path(draw, view, result.poses[: scan + 1], ESTIMATE)
    _vehicle(draw, view, result.poses[scan])
    _scale_bar(draw, view, "white")
    return image


def _birds_eye(result: RunResult, recorder: _Recorder, label: str) -> Image.Image:
    """Highest return per pixel from every scan, placed with the estimated poses."""
    view = _view_of([result], 1100)
    seen = np.isfinite(recorder.height)
    level = np.clip(np.where(seen, recorder.height, 0) / HEIGHT_LIMIT_M, 0, 1)
    # Start above the darkest colours so that the ground stands out from the background.
    colours = matplotlib.colormaps["inferno"](0.15 + 0.85 * level, bytes=True)[..., :3]
    colours[~seen] = 8
    image = view.crop(colours, -result.grid.minimum, HEIGHT_PIXEL_M, fill=8)
    draw = ImageDraw.Draw(image)
    _path(draw, view, result.poses, "#4fd1ff", width=4)
    _vehicle(draw, view, result.poses[-1], "#4fd1ff")
    _scale_bar(draw, view, "white")
    draw.text((24, 20), f"{label}: {len(result.poses)} LiDAR scans", "white", _font(26, bold=True))
    draw.text((24, 54), "placed with the estimated trajectory (blue)", "#bbbbbb", _font(18))
    bar = matplotlib.colormaps["inferno"](np.linspace(0.15, 1, 220), bytes=True)[None, :, :3]
    image.paste(Image.fromarray(np.repeat(bar, 12, axis=0)), (24, 92))
    draw.text((24, 108), "0 m", "#bbbbbb", _font(15))
    draw.text((244, 108), f"{HEIGHT_LIMIT_M:g} m height or more", "#bbbbbb", _font(15), anchor="ma")
    return image


def _view_of(results: list[RunResult], pixels: int) -> _View:
    """Smallest square window, with a small border, that shows everything observed."""
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for result in results:
        rows, cols = np.nonzero(result.grid.observed)
        for axis, cells in enumerate((cols, rows)):
            bounds = result.grid.minimum + np.array([cells.min(), cells.max() + 1]) * (
                result.grid.resolution
            )
            low[axis], high[axis] = min(low[axis], bounds[0]), max(high[axis], bounds[1])
    size = float(np.ceil((high - low).max() + 4))
    xmin, ymin = (low + high - size) / 2
    return _View(float(xmin), float(ymin), size, pixels)


def _travelled(poses: np.ndarray) -> np.ndarray:
    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _path(
    draw: ImageDraw.ImageDraw, view: _View, poses: np.ndarray, colour: str, width: int = 3
) -> None:
    if len(poses) > 1:
        draw.line(view.to_pixels(poses[:, :2, 3]), fill=colour, width=width, joint="curve")


def _vehicle(
    draw: ImageDraw.ImageDraw, view: _View, pose: np.ndarray, colour: str = ESTIMATE
) -> None:
    """Arrowhead pointing along the heading, drawn larger than life to stay visible."""
    unit = view.size / 100
    outline = np.array([[3.2, 0, 0], [-1.8, 1.9, 0], [-0.8, 0, 0], [-1.8, -1.9, 0]]) * unit
    corners = view.to_pixels(apply_transform(pose, outline)[:, :2])
    draw.polygon(corners, fill=colour, outline="white")


def _scale_bar(draw: ImageDraw.ImageDraw, view: _View, colour: str, metres: int = 20) -> None:
    length, y = metres * view.pixels / view.size, view.pixels - 16
    x = view.pixels - 16 - length
    draw.line([(x, y), (x + length, y)], fill=colour, width=3)
    draw.text((x + length / 2, y - 5), f"{metres} m", colour, _font(14), anchor="mb")


def _legend(draw: ImageDraw.ImageDraw, position: tuple[int, int]) -> None:
    x, y = position
    for name, colour in (("free", "white"), ("occupied", "black"), ("unknown", "#7f7f7f")):
        draw.rectangle([x, y, x + 16, y + 16], fill=colour, outline=MUTED)
        draw.text((x + 24, y - 1), name, MUTED, _font(15))
        x += 120


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """DejaVu Sans as shipped with Matplotlib, so figures look the same everywhere."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def _save_gif(path: Path, frames: list[Image.Image]) -> None:
    # One palette for all frames avoids flicker. It is taken from a few of them.
    samples = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
    palette = Image.fromarray(np.concatenate([np.asarray(f) for f in samples])).quantize(128)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [FRAME_MS] * (len(frames) - 1) + [LAST_FRAME_MS]
    indexed[0].save(
        path, save_all=True, append_images=indexed[1:], duration=durations, loop=0, optimize=False
    )
