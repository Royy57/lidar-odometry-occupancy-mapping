"""Read-only access to LIDAR_TOP sweeps and reference poses through nuscenes-devkit."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .errors import DataError
from .scans import Scan
from .transforms import make_transform, rotation_from_quaternion

CHANNEL = "LIDAR_TOP"


def open_dataset(data_root: str | Path, version: str) -> Any:
    """Load the nuScenes tables. Nothing is ever downloaded."""
    root = Path(data_root).expanduser()
    if not (root / version).is_dir():
        raise DataError(
            f"nuScenes metadata not found: {root / version}. Expected the data root to contain "
            f"{version}/, samples/, sweeps/ and maps/."
        )
    from nuscenes.nuscenes import NuScenes  # imported late: slow and needed only here

    try:
        return NuScenes(version=version, dataroot=str(root), verbose=False)
    except (OSError, AssertionError, ValueError, KeyError) as exc:
        raise DataError(
            f"cannot load nuScenes tables under {root / version}: {type(exc).__name__}: {exc}"
        ) from exc


def find_scene(dataset: Any, scene: str) -> dict:
    """Look up a scene by name (``scene-0061``) or by index into the scene table."""
    for record in dataset.scene:
        if record["name"] == scene:
            return record
    if scene.isdecimal() and int(scene) < len(dataset.scene):
        return dataset.scene[int(scene)]
    names = ", ".join(record["name"] for record in dataset.scene)
    raise DataError(f"scene {scene!r} not found; available: {names}")


class NuScenesScanSource:
    """Yields consecutive LIDAR_TOP sweeps of one scene, keyframes and sweeps alike."""

    name = "nuscenes"

    def __init__(self, dataset: Any, scene: str):
        self._dataset = dataset
        self.scene = find_scene(dataset, scene)

    def __iter__(self) -> Iterator[Scan]:
        first_sample = self._get("sample", self.scene["first_sample_token"])
        token = first_sample["data"].get(CHANNEL)
        if not token:
            raise DataError(f"sample {first_sample['token']} has no {CHANNEL} data")
        previous_timestamp = None
        while token:
            record = self._get("sample_data", token)
            if self._get("sample", record["sample_token"])["scene_token"] != self.scene["token"]:
                return
            timestamp = int(record["timestamp"])
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                raise DataError(
                    f"timestamps do not increase at sample_data {token}: "
                    f"{timestamp} after {previous_timestamp}"
                )
            yield self._load(record)
            previous_timestamp = timestamp
            token = record["next"]

    def _get(self, table: str, token: str) -> dict:
        try:
            return self._dataset.get(table, token)
        except KeyError as exc:
            raise DataError(f"{table} record {token!r} is missing") from exc

    def _load(self, record: dict) -> Scan:
        from nuscenes.utils.data_classes import LidarPointCloud

        path = Path(self._dataset.dataroot) / record["filename"]
        where = f"sample_data {record['token']} at {path}"
        try:
            cloud = LidarPointCloud.from_file(str(path))
        except (OSError, ValueError, AssertionError) as exc:
            raise DataError(f"cannot read {where}: {exc}") from exc
        calibration = self._get("calibrated_sensor", record["calibrated_sensor_token"])
        try:
            T_ego_sensor = make_transform(
                rotation_from_quaternion(calibration["rotation"]), calibration["translation"]
            )
        except ValueError as exc:
            raise DataError(f"bad calibration for {where}: {exc}") from exc
        return Scan(
            token=record["token"],
            timestamp_us=int(record["timestamp"]),
            points_sensor=cloud.points[:3].T.astype(np.float64),
            T_ego_sensor=T_ego_sensor,
        )


def nearest_camera_images(
    dataset: Any, scene: dict, timestamps_us: list[int], channel: str = "CAM_FRONT"
) -> list[Path]:
    """Image taken closest to each timestamp, for illustration only."""
    records = []
    token = dataset.get("sample", scene["first_sample_token"])["data"].get(channel)
    while token:
        record = dataset.get("sample_data", token)
        records.append(record)
        token = record["next"]
    if not records:
        raise DataError(f"{scene['name']} has no {channel} images")
    times = np.array([record["timestamp"] for record in records])
    paths = [
        Path(dataset.dataroot) / records[int(np.abs(times - t).argmin())]["filename"]
        for t in timestamps_us
    ]
    for path in paths:
        if not path.is_file():
            raise DataError(f"missing camera image {path}")
    return paths


class NuScenesReference:
    """Dataset ego poses, read only after estimation has finished."""

    def __init__(self, dataset: Any):
        self._dataset = dataset

    def pose(self, token: str) -> np.ndarray:
        try:
            record = self._dataset.get("sample_data", token)
            ego = self._dataset.get("ego_pose", record["ego_pose_token"])
            return make_transform(rotation_from_quaternion(ego["rotation"]), ego["translation"])
        except (KeyError, ValueError) as exc:
            raise DataError(f"no usable reference pose for sample_data {token}: {exc}") from exc
