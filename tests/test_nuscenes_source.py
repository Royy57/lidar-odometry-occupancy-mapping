import json

import numpy as np
import pytest
from nuscenes_fixture import GLOBAL_OFFSET, write_dataset

from lidar_mapping.config import SyntheticConfig
from lidar_mapping.errors import DataError
from lidar_mapping.nuscenes_source import (
    NuScenesReference,
    NuScenesScanSource,
    find_scene,
    open_dataset,
)
from lidar_mapping.synthetic import T_EGO_SENSOR, SyntheticScanSource, SyntheticWorld


@pytest.fixture
def world():
    return SyntheticWorld(SyntheticConfig(n_beams=8, n_azimuths=90), 7)


@pytest.fixture
def root(tmp_path, world):
    write_dataset(tmp_path / "data", world)
    return tmp_path / "data"


def edit_table(root, table, change):
    path = root / "v1.0-mini" / f"{table}.json"
    rows = json.loads(path.read_text())
    change(rows)
    path.write_text(json.dumps(rows))


def source(root):
    return NuScenesScanSource(open_dataset(root, "v1.0-mini"), "scene-0001")


def test_follows_keyframes_and_sweeps_in_order(root, world):
    scans = list(source(root))
    assert [s.token for s in scans] == [f"sd{i}" for i in range(7)]
    assert np.all(np.diff([s.timestamp_us for s in scans]) > 0)
    for scan, expected in zip(scans, SyntheticScanSource(world), strict=True):
        np.testing.assert_allclose(scan.points_sensor, expected.points_sensor, atol=1e-5)
        np.testing.assert_allclose(scan.T_ego_sensor, T_EGO_SENSOR, atol=1e-9)


def test_reference_poses_use_the_global_frame(root, world):
    reference = NuScenesReference(open_dataset(root, "v1.0-mini"))
    np.testing.assert_allclose(reference.pose("sd4"), GLOBAL_OFFSET @ world.poses[4], atol=1e-9)
    with pytest.raises(DataError, match="absent"):
        reference.pose("absent")


def test_stops_at_scene_boundary(root):
    def add_scene(rows):
        rows[2]["scene_token"] = "other"

    edit_table(root, "sample", add_scene)
    assert len(list(source(root))) == 6


def test_scene_lookup(root):
    dataset = open_dataset(root, "v1.0-mini")
    assert find_scene(dataset, "0") is find_scene(dataset, "scene-0001")
    for missing in ("scene-9999", "1", "-1"):
        with pytest.raises(DataError, match="scene-0001"):
            find_scene(dataset, missing)


def test_nonincreasing_timestamp_is_reported(root):
    def repeat(rows):
        rows[3]["timestamp"] = rows[2]["timestamp"]

    edit_table(root, "sample_data", repeat)
    with pytest.raises(DataError, match="sd3"):
        list(source(root))


@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_unreadable_scan_error_names_token_and_path(root, damage):
    path = root / "sweeps/LIDAR_TOP/1.pcd.bin"
    path.unlink() if damage == "missing" else path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(DataError) as error:
        list(source(root))
    assert "sd1" in str(error.value) and str(path) in str(error.value)


def test_missing_dataset_and_tables(tmp_path, root):
    with pytest.raises(DataError, match="v1.0-mini"):
        open_dataset(tmp_path / "absent", "v1.0-mini")
    (root / "v1.0-mini/scene.json").unlink()
    with pytest.raises(DataError, match="scene.json"):
        open_dataset(root, "v1.0-mini")
