from pathlib import Path

import pytest
import yaml

from lidar_mapping.config import Config, load_config
from lidar_mapping.errors import ConfigError


def test_default_values():
    c = Config()
    assert c.preprocessing.registration_min_height_m == 0.3
    assert (c.preprocessing.min_range_m, c.preprocessing.max_range_m) == (2.0, 35.0)
    assert c.preprocessing.voxel_size_m == 0.4
    assert c.preprocessing.max_registration_points == 12_000
    assert c.registration.max_correspondence_distance_m == 1.5
    assert c.registration.max_iterations == 30
    assert (c.registration.min_points, c.registration.min_fitness) == (100, 0.25)
    assert c.registration.max_rmse_m == 0.8
    assert (c.mapping.size_m, c.mapping.resolution_m) == (100.0, 0.2)
    assert (c.mapping.min_height_m, c.mapping.max_height_m) == (0.3, 2.5)
    assert (c.mapping.p_hit, c.mapping.p_free, c.mapping.log_odds_limit) == (0.7, 0.4, 4.0)


def test_effective_values_round_trip_through_yaml(tmp_path):
    original = load_config(overrides=["preprocessing.registration_min_height_m=null"])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(original.to_dict()))
    assert load_config(path) == original


def test_overrides_win_over_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("mapping: {size_m: 50, resolution_m: 0.5}\n")
    c = load_config(path, ["mapping.size_m=80", "registration.relative_rmse=1e-7"])
    assert (c.mapping.size_m, c.mapping.resolution_m) == (80.0, 0.5)
    assert c.registration.relative_rmse == 1e-7


@pytest.mark.parametrize(
    "override",
    [
        "mapping.typo=1",
        "nosection.key=1",
        "mapping.size_m",
        "mapping.size_m=abc",
        "mapping.size_m=.nan",
        "mapping.size_m=null",
        "mapping.resolution_m=0",
        "mapping.resolution_m=0.3",
        "mapping.azimuth_bin_deg=0.7",
        "mapping.p_hit=0.4",
        "registration.max_iterations=2.5",
        "registration.min_fitness=1.5",
        "preprocessing.min_range_m=40",
        "synthetic.moving_vehicle=1",
    ],
)
def test_bad_values_rejected(override):
    with pytest.raises(ConfigError):
        load_config(overrides=[override])


def test_missing_or_malformed_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "absent.yaml")
    (tmp_path / "list.yaml").write_text("- 1\n")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "list.yaml")


def test_all_points_preset_only_disables_the_height_filter():
    preset = load_config(Path(__file__).parents[1] / "configs/all_points.yaml")
    assert preset == load_config(overrides=["preprocessing.registration_min_height_m=null"])
