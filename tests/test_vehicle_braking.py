from math import inf, isnan

import pytest

from slopeaware.friction.model import FrictionEstimate
from slopeaware.simulation.vehicle import BASE, fixed_friction
from slopeaware.vehicle.braking import braking_stop, reaction_distance
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.dynamics import dynamics


def test_mechanical_stops():
    def run(g):
        return dynamics(BASE, fixed_friction(0.3), Assumptions(0.6, 0), g, 0, 10)

    flat = run(0)
    assert flat["braking_deceleration_mps2"] == pytest.approx(0.3 * 9.80665)
    assert flat["braking_distance_m"] == pytest.approx(16.9953, abs=0.0001)
    assert flat["braking_time_s"] == pytest.approx(10 / (0.3 * 9.80665))
    assert (
        run(10)["braking_distance_m"] < flat["braking_distance_m"] < run(-10)["braking_distance_m"]
    )
    assert run(-10)["required_braking_mu_for_constant_speed"] == 0.1
    for grade in (-30, -40):
        assert run(grade)["braking_status"] == "no_finite_stop"
        assert run(grade)["braking_distance_m"] == run(grade)["braking_time_s"] == inf
    assert reaction_distance(10, 1.5) == 15


def test_unknown_and_stationary():
    r = dynamics(BASE, FrictionEstimate(), Assumptions(0.6, 0), 0, 0, 10)
    assert isnan(r["braking_distance_m"]) and r["braking_status"] == "unknown"
    assert braking_stop(0, None)["braking_distance_m"] == 0
    assert braking_stop(10, 0)["braking_distance_m"] == inf
    with pytest.raises(ValueError):
        reaction_distance(10, -1)
