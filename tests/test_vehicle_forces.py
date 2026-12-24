import numpy as np
import pytest

from slopeaware.vehicle.forces import (
    G,
    angle_to_grade,
    calculate_grade_resistance,
    calculate_gravitational_acceleration_along_road,
    calculate_normal_force,
    grade_to_angle,
    kmh_to_mps,
    mph_to_mps,
    mps_to_kmh,
    mps_to_mph,
)
from slopeaware.vehicle.resistance import rolling_resistance


def test_grade_forces():
    grade = np.array([-20, -10, 0, 5, 10, 15, 20])
    theta = np.arctan(grade / 100)
    np.testing.assert_allclose(grade_to_angle(grade), theta)
    np.testing.assert_allclose(angle_to_grade(theta), grade)
    n = calculate_normal_force(1500, grade)
    f = calculate_grade_resistance(1500, grade)
    np.testing.assert_allclose(n, 1500 * 9.80665 * np.cos(theta))
    np.testing.assert_allclose(f, 1500 * 9.80665 * np.sin(theta))
    np.testing.assert_allclose(n, calculate_normal_force(1500, -grade))
    np.testing.assert_allclose(-f, calculate_grade_resistance(1500, -grade))
    np.testing.assert_allclose(-f / 1500, calculate_gravitational_acceleration_along_road(grade))
    assert calculate_normal_force(1500, 0) == 1500 * G


def test_speed_units():
    assert kmh_to_mps(36) == 10
    assert mph_to_mps(1) == pytest.approx(0.44704)
    for forward, reverse in ((kmh_to_mps, mps_to_kmh), (mph_to_mps, mps_to_mph)):
        np.testing.assert_allclose(reverse(forward([0, 5, 37])), [0, 5, 37])


@pytest.mark.parametrize(
    "function,args",
    [
        (kmh_to_mps, (-1,)),
        (mph_to_mps, (np.inf,)),
        (calculate_normal_force, ([10, 0], 5)),
        (grade_to_angle, (np.nan,)),
        (angle_to_grade, (np.pi / 2,)),
    ],
)
def test_invalid_units(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_motion_direction():
    assert rolling_resistance(1000, 0.02, 0) == 0
    assert rolling_resistance(1000, 0.02, 0, impending_forward=True) == 20
    assert rolling_resistance(1000, 0.02, 5) == 20
    assert np.isnan(rolling_resistance(1000, None, 5))
