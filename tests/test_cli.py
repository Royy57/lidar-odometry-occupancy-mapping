import csv
import json

import numpy as np
import pytest
from nuscenes_fixture import write_dataset

from lidar_mapping.cli import main
from lidar_mapping.config import Config, SyntheticConfig, load_config
from lidar_mapping.pipeline import Status, run
from lidar_mapping.scans import Scan
from lidar_mapping.synthetic import SyntheticScanSource, SyntheticWorld

FAST = ["--set", "synthetic.n_azimuths=360"]
FILTERED = ["--set", "preprocessing.registration_min_height_m=0.3"]


def metadata(path):
    return json.loads((path / "run.json").read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def synthetic(output, *extra, scans=8):
    return main(["synthetic", "--scans", str(scans), "--output", str(output), *FAST, *extra])


def test_synthetic_run_writes_every_output(tmp_path):
    out = tmp_path / "run"
    assert synthetic(out, *FILTERED) == 0
    assert {p.name for p in out.iterdir()} == {
        *("config.yaml", "scans.csv", "trajectory.csv", "map.npz", "run.json"),
        *("occupancy_map.png", "trajectory.png", "diagnostics.png"),
    }
    meta = metadata(out)
    assert meta["status"] == "completed" and meta["source"]["kind"] == "synthetic"
    assert "not nuScenes" in meta["source"]["label"]
    assert meta["scans"] == {"read": 8, "posed": 8, "mapped": 8}
    assert meta["evaluation"]["direction_agreement"] == 1
    assert 0.9 < meta["evaluation"]["path_length_ratio"] < 1.1
    assert load_config(out / "config.yaml").synthetic.n_azimuths == 360
    trajectory = rows(out / "trajectory.csv")
    assert len(trajectory) == len(rows(out / "scans.csv")) == 8
    first = [float(trajectory[0][f"T{r}{c}"]) for r in range(3) for c in range(4)]
    np.testing.assert_array_equal(np.reshape(first, (3, 4)), np.eye(4)[:3])
    saved = np.load(out / "map.npz")
    assert saved["log_odds"].shape == (500, 500) and saved["log_odds"].dtype == np.float32
    assert not saved["log_odds"][~saved["observed"]].any()


def test_repeated_runs_agree(tmp_path):
    assert synthetic(tmp_path / "a") == synthetic(tmp_path / "b") == 0
    a, b = (rows(tmp_path / name / "trajectory.csv") for name in "ab")
    for row_a, row_b in zip(a, b, strict=True):
        for key in row_a:
            if key.startswith("T"):
                assert float(row_a[key]) == pytest.approx(float(row_b[key]), abs=1e-9)
    maps = [np.load(tmp_path / name / "map.npz")["log_odds"] for name in "ab"]
    np.testing.assert_array_equal(*maps)


def test_rejection_saves_partial_run(tmp_path, capsys):
    assert synthetic(tmp_path, "--set", "registration.max_rmse_m=0.001") == 4
    meta = metadata(tmp_path)
    assert meta["status"] == "registration_rejected" and "RMSE" in meta["reason"]
    assert meta["scans"] == {"read": 2, "posed": 1, "mapped": 1}
    assert "RMSE" in rows(tmp_path / "scans.csv")[1]["rejection"]
    assert (tmp_path / "occupancy_map.png").exists()
    assert "RMSE" in capsys.readouterr().err


def test_first_scan_rejection_still_writes_metadata(tmp_path):
    assert synthetic(tmp_path, "--set", "preprocessing.min_range_m=34.99") == 4
    assert metadata(tmp_path)["scans"] == {"read": 1, "posed": 0, "mapped": 0}


def test_leaving_the_map_stops_with_a_warning(tmp_path, capsys):
    assert synthetic(tmp_path, *FILTERED, "--set", "mapping.size_m=6") == 5
    meta = metadata(tmp_path)
    assert meta["status"] == "left_map"
    assert meta["scans"]["mapped"] == meta["scans"]["posed"] - 1
    assert "mapping.size_m" in capsys.readouterr().err


def test_existing_output_needs_overwrite(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    assert synthetic(tmp_path, scans=1) == 2
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]
    assert synthetic(tmp_path, "--overwrite", scans=1) == 0
    assert (tmp_path / "keep.txt").read_text() == "mine"


def test_bad_configuration_and_missing_data(tmp_path, capsys):
    assert synthetic(tmp_path / "a", "--set", "mapping.oops=1") == 2
    command = ["nuscenes", "--data-root", str(tmp_path / "absent"), "--output", str(tmp_path / "b")]
    assert main(command) == 3
    assert "v1.0-mini" in capsys.readouterr().err
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_nuscenes_layout_gives_the_same_estimate_as_the_direct_source(tmp_path):
    """Same scans through the real devkit; the global pose offset must not leak in."""
    world = SyntheticWorld(SyntheticConfig(n_azimuths=360), 7)
    data = tmp_path / "data"
    write_dataset(data, world)
    command = ["nuscenes", "--data-root", str(data), "--max-scans", "6"]
    assert main([*command, "--output", str(tmp_path / "out")]) == 0
    meta = metadata(tmp_path / "out")
    assert meta["scans"]["read"] == 6 and meta["evaluation"]["available"]
    direct = run(SyntheticScanSource(world), Config(), 6).poses
    trajectory = rows(tmp_path / "out/trajectory.csv")
    estimate = [[float(r[f"T{i}{j}"]) for i in range(3) for j in range(4)] for r in trajectory]
    np.testing.assert_allclose(np.reshape(estimate, (-1, 3, 4)), direct[:, :3], atol=2e-3)
    reference = [[float(r[f"ref_T{i}3"]) for i in range(3)] for r in trajectory]
    np.testing.assert_allclose(reference, world.poses[:6, :3, 3], atol=1e-6)


def test_data_error_midway_keeps_partial_results(tmp_path):
    data = tmp_path / "data"
    write_dataset(data, SyntheticWorld(SyntheticConfig(n_azimuths=360), 5))
    (data / "sweeps/LIDAR_TOP/2.pcd.bin").unlink()
    command = ["nuscenes", "--data-root", str(data), "--output", str(tmp_path / "out")]
    assert main(command) == 3
    meta = metadata(tmp_path / "out")
    assert meta["scans"]["posed"] == 2 and "sd2" in meta["reason"]


class LazySource:
    """Counts how many scans have been requested."""

    name = "lazy"

    def __init__(self, scans):
        self.scans, self.requested = scans, 0

    def __iter__(self):
        for scan in self.scans:
            self.requested += 1
            yield scan


def test_scan_limit_stops_reading_and_empty_source_is_an_error():
    scans = list(SyntheticScanSource(SyntheticWorld(SyntheticConfig(n_azimuths=360), 4)))
    source = LazySource(scans)
    assert len(run(source, Config(), 2).records) == 2
    assert source.requested == 2
    assert run(LazySource([]), Config()).status is Status.DATA_ERROR


def test_scan_type_has_no_pose():
    assert set(Scan.__dataclass_fields__) == {
        *("token", "timestamp_us", "points_sensor", "T_ego_sensor"),
    }
