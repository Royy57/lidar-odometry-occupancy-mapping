import numpy as np

from lidar_mapping.config import SyntheticConfig
from lidar_mapping.synthetic import (
    T_EGO_SENSOR,
    SyntheticScanSource,
    SyntheticWorld,
    cast_rays,
)
from lidar_mapping.transforms import apply_transform, is_rigid

SMALL = SyntheticConfig(n_beams=16, n_azimuths=180, range_noise_std_m=0.0)


def test_cast_rays_known_distances():
    box = np.array([[[5.0, -1.0, 0.0], [6.0, 1.0, 3.0]]])
    down = np.array([0.0, 0.6, -0.8])
    directions = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, -1.0], down])
    np.testing.assert_allclose(
        cast_rays(np.array([0.0, 0, 2]), directions, box), [5.0, np.inf, 2.0, 2.5]
    )


def test_nearest_surface_occludes_farther_one():
    boxes = np.array([[[8.0, -1, 0], [9, 1, 3]], [[4.0, -1, 0], [5, 1, 3]]])
    assert cast_rays(np.array([0.0, 0, 1]), np.array([[1.0, 0, 0]]), boxes)[0] == 4.0


def test_scans_are_deterministic_and_reiterable():
    config = SyntheticConfig(n_beams=16, n_azimuths=180)
    source = SyntheticScanSource(SyntheticWorld(config, 3))
    first, second = list(source), list(source)
    other = list(SyntheticScanSource(SyntheticWorld(config, 3)))
    for a, b, c in zip(first, second, other, strict=True):
        np.testing.assert_array_equal(a.points_sensor, b.points_sensor)
        np.testing.assert_array_equal(a.points_sensor, c.points_sensor)


def test_points_lie_on_scene_surfaces():
    world = SyntheticWorld(SMALL, 3)
    for i, scan in enumerate(SyntheticScanSource(world)):
        points = apply_transform(world.poses[i] @ T_EGO_SENSOR, scan.points_sensor)
        boxes = world.boxes_at(i)
        outside = np.maximum(
            boxes[None, :, 0] - points[:, None], points[:, None] - boxes[None, :, 1]
        )
        to_box = np.abs(outside.max(axis=2)).min(axis=1)
        assert np.minimum(to_box, np.abs(points[:, 2])).max() < 1e-9


def test_trajectory_starts_at_origin_and_moves_forward():
    poses = SyntheticWorld(SMALL, 40).poses
    np.testing.assert_array_equal(poses[0], np.eye(4))
    assert all(is_rigid(T) for T in poses)
    np.testing.assert_allclose(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1), 0.5)
    assert np.all(np.diff(poses[:, 0, 3]) > 0)
