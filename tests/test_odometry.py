import numpy as np
import pytest

from lidar_mapping.config import PreprocessingConfig, RegistrationConfig, SyntheticConfig
from lidar_mapping.odometry import FrameToFrameOdometry
from lidar_mapping.preprocessing import prepare_scan
from lidar_mapping.registration import Registration, register, rejection_reason
from lidar_mapping.synthetic import SyntheticScanSource, SyntheticWorld
from lidar_mapping.transforms import (
    apply_transform,
    invert_transform,
    make_transform,
    rotation_angle,
    rotation_from_yaw,
    yaw_of,
)

CONFIG = RegistrationConfig()


def landmarks(n=1500):
    """Well-separated points fixed in the world."""
    return np.random.default_rng(3).uniform([-20, -20, 0], [20, 20, 6], (n, 3))


def assert_close(estimate, truth, metres, degrees):
    error = invert_transform(truth) @ estimate
    assert np.linalg.norm(error[:3, 3]) < metres
    assert np.degrees(rotation_angle(error)) < degrees


@pytest.mark.parametrize(
    ("translation", "yaw_deg"),
    [
        ([0.5, 0, 0], 0),
        ([-0.5, 0, 0], 0),
        ([0, 0.4, 0], 0),
        ([0.4, 0.1, 0.05], 1.5),
        ([0, 0, 0], 0),
    ],
)
def test_icp_recovers_known_motion_with_the_right_sign(translation, yaw_deg):
    truth = make_transform(rotation_from_yaw(np.radians(yaw_deg)), translation)
    previous = landmarks()
    current = apply_transform(invert_transform(truth), previous)
    result = register(current, previous, CONFIG)
    assert rejection_reason(result, CONFIG) is None
    assert_close(result.T_prev_cur, truth, 1e-3, 0.01)


def test_poses_compose_in_the_moving_frame():
    """Driving a left-hand arc: composing in the wrong order would miss the endpoint."""
    step = make_transform(rotation_from_yaw(np.radians(3)), [0.5, 0, 0])
    world, truth = landmarks(), np.eye(4)
    odometry = FrameToFrameOdometry(CONFIG)
    np.testing.assert_array_equal(odometry.update(world).T_world_ego, np.eye(4))
    for _ in range(20):
        truth = truth @ step
        pose = odometry.update(apply_transform(invert_transform(truth), world)).T_world_ego
        assert_close(pose, truth, 0.01, 0.05)
    assert pose[0, 3] > 7 and pose[1, 3] > 4
    assert np.degrees(yaw_of(pose)) == pytest.approx(60, abs=0.1)


def ray_cast_forward_motion(preprocessing):
    """Estimated x of each pose over six scans, 2.5 m of driving."""
    world = SyntheticWorld(SyntheticConfig(), 6)
    odometry = FrameToFrameOdometry(CONFIG)
    return [
        odometry.update(prepare_scan(scan, preprocessing).registration_points).T_world_ego[0, 3]
        for scan in SyntheticScanSource(world)
    ]


def test_ray_cast_scene_moves_forward_by_the_right_amount():
    x = ray_cast_forward_motion(PreprocessingConfig())
    assert np.all(np.diff(x) > 0)
    assert x[-1] == pytest.approx(2.5, rel=0.1)


def test_ground_rings_shorten_the_estimate():
    """Documents why ground points are left out of ICP by default."""
    x = ray_cast_forward_motion(PreprocessingConfig(registration_min_height_m=None))
    assert np.all(np.diff(x) > 0)
    assert x[-1] < 0.8 * 2.5


def result_with(**changes):
    values = {
        "T_prev_cur": np.eye(4),
        "fitness": 0.9,
        "rmse_m": 0.2,
        "n_correspondences": 500,
        "elapsed_s": 0.0,
    }
    return Registration(**(values | changes))


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, None),
        ({"fitness": 0.25, "rmse_m": 0.8}, None),
        ({"n_correspondences": 0}, "no correspondences"),
        ({"fitness": 0.24}, "fitness"),
        ({"fitness": np.nan}, "fitness"),
        ({"rmse_m": 0.81}, "RMSE"),
        ({"rmse_m": np.nan}, "RMSE"),
        ({"T_prev_cur": np.eye(4) * 2}, "rigid"),
        ({"T_prev_cur": np.full((4, 4), np.nan)}, "rigid"),
    ],
)
def test_quality_checks(changes, expected):
    reason = rejection_reason(result_with(**changes), CONFIG)
    assert reason is None if expected is None else expected in reason


def test_too_few_points_rejected_before_icp():
    step = FrameToFrameOdometry(CONFIG).update(landmarks(99))
    assert step.T_world_ego is None and step.registration is None
    assert "insufficient geometry: 99" in step.rejection


def test_disjoint_scans_rejected_and_state_kept():
    odometry = FrameToFrameOdometry(CONFIG)
    odometry.update(landmarks())
    step = odometry.update(landmarks() + [500, 0, 0])
    assert step.T_world_ego is None and step.rejection == "no correspondences"
    np.testing.assert_allclose(odometry.update(landmarks()).T_world_ego, np.eye(4), atol=1e-9)
