import numpy as np
import pytest
from pyquaternion import Quaternion

from lidar_mapping.transforms import (
    apply_transform,
    compose,
    invert_transform,
    is_rigid,
    make_transform,
    rotation_angle,
    rotation_from_quaternion,
    rotation_from_yaw,
    yaw_of,
)


def random_transform(rng):
    return make_transform(rotation_from_quaternion(rng.normal(size=4)), rng.normal(size=3) * 10)


def test_apply_transform_matches_homogeneous_columns():
    rng = np.random.default_rng(0)
    T, points = random_transform(rng), rng.normal(size=(50, 3))
    expected = (T @ np.vstack([points.T, np.ones(50)]))[:3].T
    np.testing.assert_allclose(apply_transform(T, points), expected, atol=1e-12)


def test_known_yaw_and_translation():
    T = make_transform(rotation_from_yaw(np.pi / 2), [10, 0, 0])
    np.testing.assert_allclose(
        apply_transform(T, np.array([[1.0, 0, 0]])), [[10, 1, 0]], atol=1e-12
    )
    assert yaw_of(T) == pytest.approx(np.pi / 2)


def test_inverse_and_composition_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        T_ab, T_bc, points = random_transform(rng), random_transform(rng), rng.normal(size=(5, 3))
        np.testing.assert_allclose(compose(T_ab, invert_transform(T_ab)), np.eye(4), atol=1e-12)
        np.testing.assert_allclose(
            apply_transform(compose(T_ab, T_bc), points),
            apply_transform(T_ab, apply_transform(T_bc, points)),
            atol=1e-11,
        )


def test_long_chains_stay_rigid():
    step = make_transform(rotation_from_yaw(0.01), [0.5, 0, 0])
    step[:3, :3] *= 1 + 1e-7
    T = np.eye(4)
    for _ in range(5000):
        T = compose(T, step)
    assert is_rigid(T, tolerance=1e-12)


def test_quaternion_matches_devkit_convention():
    rng = np.random.default_rng(2)
    for _ in range(20):
        q = Quaternion(rng.normal(size=4)).normalised
        np.testing.assert_allclose(
            rotation_from_quaternion(q.elements), q.rotation_matrix, atol=1e-12
        )


@pytest.mark.parametrize("bad", [[0, 0, 0, 0], [1, 0, 0], [np.nan, 0, 0, 1]])
def test_bad_quaternion_rejected(bad):
    with pytest.raises(ValueError):
        rotation_from_quaternion(bad)


def test_is_rigid_rejects_invalid_matrices():
    assert is_rigid(np.eye(4))
    reflection, scaled, nonfinite, projective = (np.eye(4) for _ in range(4))
    reflection[0, 0] = -1
    scaled[:3, :3] *= 1.01
    nonfinite[0, 3] = np.nan
    projective[3, 0] = 0.1
    for bad in (reflection, scaled, nonfinite, projective, np.eye(3)):
        assert not is_rigid(bad)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.3, np.pi - 1e-6, np.pi])
def test_rotation_angle(angle):
    T = make_transform(rotation_from_yaw(-angle), [0, 0, 0])
    assert rotation_angle(T) == pytest.approx(angle, abs=1e-12)
