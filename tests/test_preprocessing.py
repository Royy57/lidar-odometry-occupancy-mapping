import numpy as np

from lidar_mapping.config import PreprocessingConfig
from lidar_mapping.preprocessing import downsample, prepare_scan
from lidar_mapping.scans import Scan
from lidar_mapping.synthetic import T_EGO_SENSOR


def scan_of(points):
    return Scan("t", 0, np.asarray(points, dtype=float), T_EGO_SENSOR)


def test_range_is_horizontal_in_the_sensor_frame_and_nonfinite_is_dropped():
    prepared = prepare_scan(
        scan_of(
            [
                [0, 1.9, 0],  # too close
                [0, 2.0, 50],  # height does not count towards range
                [35, 0, 0],
                [0, 35.1, 0],  # too far
                [np.nan, 5, 0],
                [5, np.inf, 0],
            ]
        ),
        PreprocessingConfig(),
    )
    # Sensor y points along ego x, sensor x along ego -y.
    np.testing.assert_allclose(
        prepared.mapping_points, [[2.94, 0, 51.84], [0.94, -35, 1.84]], atol=1e-12
    )
    assert (prepared.raw_count, prepared.nonfinite_count) == (6, 2)
    np.testing.assert_allclose(prepared.sensor_origin, [0.94, 0, 1.84])


def test_voxels_average_their_points():
    points = np.array([[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [5.0, 5.0, 5.0]])
    reduced = downsample(points, 0.4, 100, 0)
    np.testing.assert_allclose(reduced[np.argsort(reduced[:, 0])], [[0.15, 0.1, 0.1], [5, 5, 5]])


def test_cap_is_deterministic_and_leaves_mapping_points_alone():
    points = np.random.default_rng(0).uniform(-20, 20, (5000, 3))
    config = PreprocessingConfig(max_registration_points=500)
    a, b = (prepare_scan(scan_of(points), config) for _ in range(2))
    assert len(a.registration_points) == 500
    np.testing.assert_array_equal(a.registration_points, b.registration_points)
    distance = np.hypot(points[:, 0], points[:, 1])
    assert len(a.mapping_points) == np.count_nonzero(distance >= 2)


def test_optional_height_filter_applies_to_registration_only():
    points = np.random.default_rng(0).uniform([-20, -20, -2], [20, 20, 2], (2000, 3))
    prepared = prepare_scan(scan_of(points), PreprocessingConfig(registration_min_height_m=0.5))
    assert prepared.registration_points[:, 2].min() >= 0.5
    assert prepared.mapping_points[:, 2].min() < 0.5


def test_empty_scan_is_handled():
    prepared = prepare_scan(scan_of(np.empty((0, 3))), PreprocessingConfig())
    assert prepared.registration_points.shape == prepared.mapping_points.shape == (0, 3)
