"""Static figures. Uses the Agg backend directly, so no display is ever needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .evaluation import relative_motions
from .occupancy import OccupancyGrid

ESTIMATE, REFERENCE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def _figure(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.set_axisbelow(True)


def plot_map(path: Path, grid: OccupancyGrid, poses: np.ndarray, title: str) -> None:
    """Unknown gray, free white, occupied black, with the estimated path on top."""
    figure = _figure(8, 8)
    ax = figure.add_subplot()
    ax.imshow(
        grid.probability(),
        cmap="gray_r",
        vmin=0,
        vmax=1,
        origin="lower",
        extent=grid.extent,
        interpolation="nearest",
    )
    x, y = poses[:, 0, 3], poses[:, 1, 3]
    ax.plot(x, y, color=ESTIMATE, linewidth=2, label="Estimated trajectory")
    ax.plot(x[0], y[0], "o", color=ESTIMATE, markeredgecolor="white", markersize=9, label="Start")
    ax.plot(x[-1], y[-1], "s", color=ESTIMATE, markeredgecolor="white", markersize=9, label="End")
    _style(ax, title, "x, forward at start (m)", "y, left at start (m)")
    ax.set_xlim(grid.extent[:2])
    ax.set_ylim(grid.extent[2:])
    ax.legend(loc="upper right", labelcolor=INK, framealpha=1, edgecolor=GRID)
    figure.savefig(path, dpi=150)


def plot_trajectory(
    path: Path, estimate: np.ndarray, reference: np.ndarray | None, title: str
) -> None:
    figure = _figure(9, 5)
    ax = figure.add_subplot()
    series = [(reference, REFERENCE, "Reference")] if reference is not None else []
    for poses, colour, label in [*series, (estimate, ESTIMATE, "Estimate")]:
        x, y = poses[:, 0, 3], poses[:, 1, 3]
        ax.plot(x, y, color=colour, linewidth=2, label=label)
        ax.plot(x[-1], y[-1], "o", color=colour, markeredgecolor="white", markersize=9)
    _style(ax, f"{title}\nDots mark the last pose", "x (m)", "y (m)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.08)
    if series:
        ax.legend(labelcolor=INK, frameon=False)
    figure.savefig(path, dpi=150)


def plot_diagnostics(
    path: Path,
    estimate: np.ndarray,
    reference: np.ndarray | None,
    fitness: np.ndarray,
    rmse: np.ndarray,
    title: str,
) -> None:
    """Per-scan motion, drift and ICP quality as stacked panels on one scan axis."""
    figure = _figure(9, 9)
    axes = figure.subplots(4, 1, sharex=True)
    scan = np.arange(1, len(estimate))
    if reference is not None:
        forward = relative_motions(reference)[:, 0, 3]
        axes[0].plot(scan, forward, color=REFERENCE, linewidth=2, label="Reference")
        error = np.linalg.norm(estimate[:, :3, 3] - reference[:, :3, 3], axis=1)
        axes[1].plot(np.arange(len(error)), error, color=ESTIMATE, linewidth=2)
    else:
        axes[1].text(0.5, 0.5, "No reference poses", transform=axes[1].transAxes, color=MUTED)
    axes[0].plot(
        scan, relative_motions(estimate)[:, 0, 3], color=ESTIMATE, linewidth=2, label="Estimate"
    )
    axes[2].plot(scan, fitness, color=ESTIMATE, linewidth=2)
    axes[3].plot(scan, rmse, color=ESTIMATE, linewidth=2)
    labels = [
        ("Forward motion per scan", "m"),
        ("Position error against reference", "m"),
        ("ICP fitness", "fraction of points"),
        ("ICP inlier RMSE", "m"),
    ]
    for ax, (name, unit) in zip(axes, labels, strict=True):
        _style(ax, name, "", unit)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        low, high = ax.get_ylim()
        ax.set_ylim(min(0.0, low), max(high, 0.0))
    axes[2].set_ylim(0, 1.05)
    axes[-1].set_xlabel("Scan index", color=MUTED)
    if reference is not None:
        axes[0].legend(labelcolor=INK, frameon=False, ncols=2, loc="lower right")
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    figure.savefig(path, dpi=150)
