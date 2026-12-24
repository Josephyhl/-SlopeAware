from math import inf, sqrt

import pytest

from slopeaware.simulation.vehicle import BASE, ELLIPSE_POINTS, fixed_friction
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.cornering import combined_utilization
from slopeaware.vehicle.dynamics import dynamics
from slopeaware.vehicle.forces import G


def test_cornering():
    for radius in (15, 30, 50, 100, inf):
        r = dynamics(BASE, fixed_friction(0.2), Assumptions(0.8, 0), 0, -1 / radius, 5)
        assert r["lateral_acceleration_required_mps2"] == pytest.approx(25 / radius)
        assert r["lateral_acceleration_available_mps2"] == pytest.approx(1.96133)
        assert r["lateral_force_required_n"] == pytest.approx(1500 * 25 / radius)
        assert r["theoretical_lateral_speed_mps"] == pytest.approx(sqrt(0.2 * G * radius))


def test_ellipse():
    assert [combined_utilization(*p) for p in ELLIPSE_POINTS] == pytest.approx([1, 1.131371, 0.5])
    for accel, expected in ((0.08 * G, 0.8), (-0.08 * G, 0.4)):
        r = dynamics(
            BASE,
            fixed_friction(0.2),
            Assumptions(0.5, 0),
            0,
            0.16 * G / 25,
            5,
            requested_acceleration_mps2=accel,
        )
        assert r["longitudinal_utilization"] == pytest.approx(expected)
        assert r["lateral_utilization"] == pytest.approx(0.8)
        assert r["remaining_longitudinal_capacity_n"] == pytest.approx(
            0 if accel > 0 else 0.04 * G * 1500
        )


def test_zero_limits():
    for grade, k, expected in ((0, 0, 0), (10, 0, inf), (0, 0.01, inf)):
        r = dynamics(BASE, fixed_friction(0), Assumptions(0, 0), grade, k, 5)
        assert r["combined_utilization"] == expected
        assert r["remaining_lateral_capacity_n"] == 0
