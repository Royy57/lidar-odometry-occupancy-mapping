import numpy as np
import pytest

from lidar_mapping.config import MappingConfig, SyntheticConfig
from lidar_mapping.errors import MapBoundsError
from lidar_mapping.occupancy import (
    OccupancyGrid,
    ScanRays,
    bresenham_line,
    bresenham_rays,
    select_rays,
)
from lidar_mapping.synthetic import T_EGO_SENSOR, SyntheticScanSource, SyntheticWorld
from lidar_mapping.transforms import apply_transform, make_transform, rotation_from_yaw

HIT, FREE = np.log(0.7 / 0.3), np.log(0.4 / 0.6)
TINY = MappingConfig(size_m=10, resolution_m=1.0)
ORIGIN = np.array([0.5, 0.5, 1.0])


def rays(*xy, origin=ORIGIN):
    return ScanRays(origin, np.array([[x, y, 1.0] for x, y in xy]).reshape(-1, 3))


def cell(grid, x, y):
    return tuple(grid.cells_of(np.array([[x, y]]))[0])


@pytest.mark.parametrize(
    ("end", "expected"),
    [
        ((0, 0), [(0, 0)]),
        ((0, 3), [(0, 0), (0, 1), (0, 2), (0, 3)]),
        ((-3, 0), [(0, 0), (-1, 0), (-2, 0), (-3, 0)]),
        ((2, -2), [(0, 0), (1, -1), (2, -2)]),
        ((1, 4), [(0, 0), (0, 1), (1, 2), (1, 3), (1, 4)]),
    ],
)
def test_bresenham_known_lines(end, expected):
    assert bresenham_line(0, 0, *end) == expected


def test_vectorised_bresenham_equals_reference_in_every_direction():
    start = np.array([5, -3])
    ends = np.array([(r, c) for r in range(-10, 21) for c in range(-18, 13)])
    expected = [cell for end in ends for cell in bresenham_line(*start, *end)]
    np.testing.assert_array_equal(bresenham_rays(start, ends), expected)
    assert bresenham_rays(start, np.empty((0, 2), dtype=int)).shape == (0, 2)


def test_cell_indexing_is_row_y_column_x_and_half_open():
    grid = OccupancyGrid(TINY)
    np.testing.assert_array_equal(
        grid.cells_of(np.array([[-5.0, -5.0], [4.99, -5.0], [-5.0, 4.99], [0, 0]])),
        [[0, 0], [0, 9], [9, 0], [5, 5]],
    )
    outside = grid.cells_of(np.array([[5.0, 0], [0, 5.0], [-5.001, 0]]))
    assert not grid.contains(outside).any()


def test_single_ray_log_odds():
    grid = OccupancyGrid(TINY)
    grid.integrate(rays((3.5, 0.5)), np.eye(4))
    expected = np.zeros((10, 10))
    expected[5, 5:8], expected[5, 8] = FREE, HIT
    np.testing.assert_allclose(grid.log_odds, expected, atol=1e-6)
    np.testing.assert_array_equal(grid.observed, expected != 0)
    assert grid.log_odds.dtype == np.float32
    p = grid.probability()
    assert p[5, 8] == pytest.approx(0.7) and p[5, 6] == pytest.approx(0.4)
    assert p[0, 0] == 0.5


def test_each_cell_updates_once_and_hits_beat_free_space():
    grid = OccupancyGrid(TINY)
    # The far ray passes through the near hit; two returns share the near cell.
    grid.integrate(rays((2.5, 0.5), (2.6, 0.4), (4.5, 0.5)), np.eye(4))
    np.testing.assert_allclose(grid.log_odds[5, 5:], [FREE, FREE, HIT, FREE, HIT], atol=1e-6)


def test_log_odds_accumulate_and_clamp():
    grid = OccupancyGrid(TINY)
    for _ in range(3):
        grid.integrate(rays((3.5, 0.5)), np.eye(4))
    assert grid.log_odds[5, 8] == pytest.approx(3 * HIT, abs=1e-5)
    for _ in range(50):
        grid.integrate(rays((3.5, 0.5)), np.eye(4))
    assert (grid.log_odds.min(), grid.log_odds.max()) == (-4.0, 4.0)


@pytest.mark.parametrize(
    "end", [(50, 0.5), (-50, 0.5), (0.5, 50), (0.5, -50), (40, 33), (5.0, 0.5)]
)
def test_clipped_rays_clear_space_without_false_hits(end):
    grid = OccupancyGrid(TINY)
    grid.integrate(rays(end), np.eye(4))
    assert grid.log_odds.max() == 0
    rows, cols = np.nonzero(grid.observed)
    assert {rows.min(), rows.max(), cols.min(), cols.max()} & {0, 9}


def test_pose_moves_origin_and_endpoints():
    grid = OccupancyGrid(TINY)
    pose = make_transform(rotation_from_yaw(np.pi / 2), [1.0, -2.0, 0])
    grid.integrate(rays((3.5, 0.5)), pose)
    # Ego (3.5, 0.5) -> world (0.5, 1.5); ego (0.5, 0.5) -> world (0.5, -1.5).
    assert grid.log_odds[cell(grid, 0.5, 1.5)] == pytest.approx(HIT)
    assert grid.log_odds[cell(grid, 0.5, -1.5)] == pytest.approx(FREE)
    assert np.count_nonzero(grid.observed) == 4


def test_sensor_outside_map_stops_without_changing_it():
    grid = OccupancyGrid(TINY)
    with pytest.raises(MapBoundsError, match="mapping.size_m"):
        grid.integrate(rays((1, 1)), make_transform(np.eye(3), [4.5, 0, 0]))
    assert not grid.observed.any() and not grid.log_odds.any()


def test_scan_without_obstacles_changes_nothing():
    grid = OccupancyGrid(TINY)
    grid.integrate(rays(), np.eye(4))
    assert not grid.observed.any()


def test_select_rays_filters_height_and_keeps_nearest_per_bin():
    origin = np.array([1.0, 0.0, 1.8])
    points = np.array(
        [
            [11.0, 0.01, 1.0],
            [6.0, 0.01, 1.0],  # same bin, nearer
            [3.0, 0.01, 0.29],  # too low
            [3.0, 0.01, 2.51],  # too high
            [1.0, 7.0, 0.3],
            [1.0, -7.0, 2.5],
            [9.0, -1e-18, 1.0],  # azimuth rounds to 360 degrees: wraps into bin 0
        ]
    )
    selected = select_rays(points, origin, MappingConfig()).endpoints
    np.testing.assert_array_equal(selected, points[[1, 4, 5]])


def test_map_built_with_true_poses_matches_scene_geometry():
    world = SyntheticWorld(SyntheticConfig(moving_vehicle=False), 12)
    config = MappingConfig()
    grid = OccupancyGrid(config)
    for pose, scan in zip(world.poses, SyntheticScanSource(world), strict=True):
        points = apply_transform(T_EGO_SENSOR, scan.points_sensor)
        points = points[np.hypot(*(points - T_EGO_SENSOR[:3, 3])[:, :2].T) < 35]
        grid.integrate(select_rays(points, T_EGO_SENSOR[:3, 3], config), pose)
    rows, cols = np.nonzero(grid.log_odds > 0)
    centres = np.stack([cols, rows], axis=1) * 0.2 + 0.1 - 50
    boxes = world.static_boxes[:, :, :2]
    outside = np.maximum(boxes[None, :, 0] - centres[:, None], centres[:, None] - boxes[None, :, 1])
    distance = np.abs(outside.max(axis=2)).min(axis=1)
    assert len(rows) > 300
    assert np.mean(distance < 0.2) > 0.98
    # The driven path itself must be free.
    path = grid.cells_of(world.poses[:, :2, 3])
    assert np.all(grid.log_odds[path[:, 0], path[:, 1]][2:] < 0)
