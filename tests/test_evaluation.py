import numpy as np
import pytest

from lidar_mapping.evaluation import evaluate, reference_in_world
from lidar_mapping.transforms import make_transform, rotation_from_yaw


def straight(step, n=11, yaw=0.0):
    direction = np.array([np.cos(yaw), np.sin(yaw), 0])
    return np.array([make_transform(np.eye(3), i * step * direction) for i in range(n)])


def test_perfect_estimate_has_no_error():
    metrics = evaluate(straight(0.5), straight(0.5))
    assert metrics["position_error_max_m"] == metrics["step_translation_error_rmse_m"] == 0
    assert metrics["path_length_ratio"] == metrics["direction_agreement"] == 1


def test_known_scale_error():
    metrics = evaluate(straight(0.4), straight(0.5))
    assert metrics["final_position_error_m"] == pytest.approx(1.0)
    assert metrics["final_drift_percent"] == pytest.approx(20)
    assert metrics["path_length_ratio"] == pytest.approx(0.8)
    assert metrics["step_translation_error_rmse_m"] == pytest.approx(0.1)
    assert metrics["zero_motion_step_error_rmse_m"] == pytest.approx(0.5)


def test_reversed_motion_is_flagged():
    assert evaluate(straight(-0.5), straight(0.5))["direction_agreement"] == 0


def test_stationary_reference_leaves_ratios_undefined():
    metrics = evaluate(straight(0.0), straight(0.0))
    assert metrics["path_length_ratio"] is metrics["final_drift_percent"] is None
    assert metrics["direction_agreement"] is None


def test_global_offset_does_not_matter():
    offset = make_transform(rotation_from_yaw(2.0), [600, 1600, 3])
    np.testing.assert_allclose(reference_in_world(offset @ straight(0.5)), straight(0.5), atol=1e-9)


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        evaluate(straight(0.5, 3), straight(0.5, 4))


def test_vertical_drift_is_separated_from_horizontal():
    drifted = straight(0.5)
    drifted[-1] = drifted[-1] @ make_transform(rotation_from_yaw(np.radians(-2)), [0.3, 0.4, 1.2])
    metrics = evaluate(drifted, straight(0.5))
    assert metrics["final_position_error_m"] == pytest.approx(1.3)
    assert metrics["final_horizontal_error_m"] == pytest.approx(0.5)
    assert metrics["final_heading_error_deg"] == pytest.approx(-2)
