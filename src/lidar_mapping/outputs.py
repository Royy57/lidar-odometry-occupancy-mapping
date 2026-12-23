"""Writes everything a run produced into one directory."""

from __future__ import annotations

import csv
import json
import platform
import resource
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import __version__
from .config import Config
from .errors import DataError
from .evaluation import evaluate, reference_in_world
from .pipeline import RunResult
from .plotting import plot_diagnostics, plot_map, plot_trajectory
from .scans import ReferenceSource


def write_run(
    directory: Path,
    result: RunResult,
    config: Config,
    source: dict[str, Any],
    reference: ReferenceSource | None,
) -> dict[str, Any]:
    """Save data, figures and metadata, for partial runs too. Returns the metadata."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
    _write_scans(directory / "scans.csv", result)
    np.savez_compressed(
        directory / "map.npz",
        log_odds=result.grid.log_odds,
        observed=result.grid.observed,
        extent_m=np.array(result.grid.extent),
        resolution_m=result.grid.resolution,
    )
    poses = result.poses
    reference_poses, evaluation = _evaluate(result, reference)
    _write_trajectory(directory / "trajectory.csv", result, reference_poses)
    if len(poses):
        title = f"{source['label']}, {len(poses)} scans"
        if result.status != "completed":
            title += f" (stopped early: {result.status.value})"
        plot_map(directory / "occupancy_map.png", result.grid, poses, title)
        plot_trajectory(directory / "trajectory.png", poses, reference_poses, title)
        if len(poses) > 1:
            registrations = [r.registration for r in result.accepted[1:]]
            plot_diagnostics(
                directory / "diagnostics.png",
                poses,
                reference_poses,
                np.array([r.fitness for r in registrations]),
                np.array([r.rmse_m for r in registrations]),
                title,
            )
    metadata = {
        "status": result.status.value,
        "reason": result.reason,
        "source": source,
        "scans": {
            "read": len(result.records),
            "posed": len(poses),
            "mapped": sum(r.mapped for r in result.records),
        },
        "evaluation": evaluation,
        "performance": _performance(result),
        "environment": _environment(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (directory / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


def _evaluate(
    result: RunResult, reference: ReferenceSource | None
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if reference is None or not result.accepted:
        return None, {"available": False, "reason": "no reference or no accepted poses"}
    try:
        poses = reference_in_world([reference.pose(r.token) for r in result.accepted])
    except DataError as exc:
        return None, {"available": False, "reason": str(exc)}
    if len(poses) < 2:
        return poses, {"available": False, "reason": "fewer than two accepted poses"}
    return poses, {"available": True, **evaluate(result.poses, poses)}


def _write_scans(path: Path, result: RunResult) -> None:
    stages = ("load", "preprocess", "register", "map")
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "index token timestamp_us raw_points nonfinite_points registration_points "
            "mapping_points correspondences fitness rmse_m icp_s".split()
            + [f"{stage}_s" for stage in stages]
            + ["mapped", "rejection"]
        )
        for i, r in enumerate(result.records):
            icp = r.registration
            quality = (
                [icp.n_correspondences, icp.fitness, icp.rmse_m, f"{icp.elapsed_s:.6f}"]
                if icp
                else [""] * 4
            )
            writer.writerow(
                [i, r.token, r.timestamp_us, r.raw_points, r.nonfinite_points]
                + [r.registration_points, r.mapping_points, *quality]
                + [f"{r.seconds[s]:.6f}" if s in r.seconds else "" for s in stages]
                + [r.mapped, r.rejection or ""]
            )


def _write_trajectory(path: Path, result: RunResult, reference: np.ndarray | None) -> None:
    """Top three rows of each T_W_cur, row-major, with the reference next to it."""
    names = [f"{r}{c}" for r in range(3) for c in range(4)]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["index", "token", "timestamp_us"]
            + [f"T{n}" for n in names]
            + ([f"ref_T{n}" for n in names] if reference is not None else [])
        )
        for i, record in enumerate(result.accepted):
            row = [i, record.token, record.timestamp_us, *record.T_world_ego[:3].ravel()]
            writer.writerow(row + ([] if reference is None else list(reference[i][:3].ravel())))


def _performance(result: RunResult) -> dict[str, Any]:
    per_stage = {}
    for stage in ("load", "preprocess", "register", "map"):
        values = [1e3 * r.seconds[stage] for r in result.records if stage in r.seconds]
        if values:
            per_stage[stage] = {
                "median_ms": round(float(np.median(values)), 3),
                "max_ms": round(max(values), 3),
            }
    # ru_maxrss is in KiB on Linux and in bytes on macOS.
    unit = 1024**2 if sys.platform == "darwin" else 1024
    return {
        "wall_s": round(result.wall_seconds, 3),
        "stages": per_stage,
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit, 1),
    }


def _environment() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "open3d", "nuscenes-devkit", "matplotlib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "lidar_mapping": __version__,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def _git_commit() -> str | None:
    """Commit of this checkout, marked when there are uncommitted changes."""
    git = ["git", "-C", str(Path(__file__).parent)]
    try:
        commit, changes = (
            subprocess.run([*git, *args], capture_output=True, text=True, check=True).stdout.strip()
            for args in (["rev-parse", "HEAD"], ["status", "--porcelain"])
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if changes else "")
