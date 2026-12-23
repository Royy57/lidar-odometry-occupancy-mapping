"""Writes synthetic scans to disk in the nuScenes layout.

This tests the dataset code path with the real devkit. It is NOT nuScenes data and
results obtained from it say nothing about performance on the dataset.
"""

import json
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

from lidar_mapping.synthetic import SyntheticScanSource, SyntheticWorld
from lidar_mapping.transforms import make_transform, rotation_from_yaw

GLOBAL_OFFSET = make_transform(rotation_from_yaw(2.0), np.array([600.0, 1600.0, 0.0]))
SCANS_PER_SAMPLE = 3


def _quaternion(rotation):
    return Quaternion(matrix=rotation, atol=1e-6, rtol=1e-6).elements.tolist()


def write_dataset(root: Path, world: SyntheticWorld) -> list[str]:
    """Create the dataset and return its LIDAR_TOP sample_data tokens in order."""
    tables = {
        name: []
        for name in "category attribute visibility instance sensor calibrated_sensor ego_pose log "
        "scene sample sample_data sample_annotation map".split()
    }
    (root / "v1.0-mini").mkdir(parents=True)
    for folder in ("maps", "samples/LIDAR_TOP", "sweeps/LIDAR_TOP"):
        (root / folder).mkdir(parents=True)
    (root / "maps/mask.png").touch()
    tables["map"].append(
        {"token": "map", "log_tokens": ["log"], "category": "x", "filename": "maps/mask.png"}
    )
    tables["log"].append({"token": "log", "logfile": "", "vehicle": "", "location": ""})
    tables["sensor"].append({"token": "lidar", "channel": "LIDAR_TOP", "modality": "lidar"})
    scans = list(SyntheticScanSource(world))
    tokens = [f"sd{i}" for i in range(len(scans))]
    n_samples = (len(scans) - 1) // SCANS_PER_SAMPLE + 1
    tables["scene"].append(
        {
            "token": "scene",
            "log_token": "log",
            "name": "scene-0001",
            "description": "synthetic test fixture",
            "nbr_samples": n_samples,
            "first_sample_token": "s0",
            "last_sample_token": f"s{n_samples - 1}",
        }
    )
    for s in range(n_samples):
        tables["sample"].append(
            {
                "token": f"s{s}",
                "scene_token": "scene",
                "timestamp": 1_000_000 + scans[s * SCANS_PER_SAMPLE].timestamp_us,
                "prev": f"s{s - 1}" if s else "",
                "next": f"s{s + 1}" if s + 1 < n_samples else "",
            }
        )
    tables["calibrated_sensor"].append(
        {
            "token": "calibration",
            "sensor_token": "lidar",
            "translation": scans[0].T_ego_sensor[:3, 3].tolist(),
            "rotation": _quaternion(scans[0].T_ego_sensor[:3, :3]),
            "camera_intrinsic": [],
        }
    )
    for i, scan in enumerate(scans):
        keyframe = i % SCANS_PER_SAMPLE == 0
        filename = f"{'samples' if keyframe else 'sweeps'}/LIDAR_TOP/{i}.pcd.bin"
        columns = np.zeros((len(scan.points_sensor), 5), dtype=np.float32)
        columns[:, :3] = scan.points_sensor
        columns.tofile(root / filename)
        T_global_ego = GLOBAL_OFFSET @ world.poses[i]
        tables["ego_pose"].append(
            {
                "token": f"pose{i}",
                "timestamp": 1_000_000 + scan.timestamp_us,
                "translation": T_global_ego[:3, 3].tolist(),
                "rotation": _quaternion(T_global_ego[:3, :3]),
            }
        )
        tables["sample_data"].append(
            {
                "token": tokens[i],
                "sample_token": f"s{i // SCANS_PER_SAMPLE}",
                "ego_pose_token": f"pose{i}",
                "calibrated_sensor_token": "calibration",
                "timestamp": 1_000_000 + scan.timestamp_us,
                "is_key_frame": keyframe,
                "fileformat": "pcd",
                "filename": filename,
                "prev": tokens[i - 1] if i else "",
                "next": tokens[i + 1] if i + 1 < len(scans) else "",
            }
        )
    for name, rows in tables.items():
        (root / "v1.0-mini" / f"{name}.json").write_text(json.dumps(rows))
    return tokens
