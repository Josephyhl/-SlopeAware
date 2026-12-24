from math import nan

import pytest

from slopeaware.friction.model import FrictionEstimate
from slopeaware.risk.constraints import State, classify, evaluate_interval
from slopeaware.simulation.vehicle import BASE, fixed_friction
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.dynamics import dynamics


def local(grade=0, curve=0, mu=0.2, snow=0, accel=0):
    f = fixed_friction(mu) if mu is not None else FrictionEstimate()
    row = dynamics(
        BASE,
        f,
        Assumptions(0.7, 0.02),
        grade,
        curve,
        10,
        snow_depth_cm=snow,
        requested_acceleration_mps2=accel,
    )
    return evaluate_interval(dict(row, grade_pct=grade, curvature_per_m=curve, speed_mps=10))


def test_equilibrium_and_tolerance():
    for value in (0, 1e-13, -1e-13):
        assert classify(value) == State.WITHIN_CONSTRAINT
    assert classify(1e-13, tolerance=0) == State.EXCEEDED
    assert classify(nan) == State.UNKNOWN
    assert classify(nan, False) == State.NOT_APPLICABLE
    assert local(12)["exceeded_constraint_count"] == 0
    assert local(12.1)["traction_constraint"] == State.EXCEEDED
    assert local(0, accel=2)["traction_constraint"] == State.EXCEEDED
    assert local(-5)["traction_constraint"] == State.NOT_APPLICABLE
    with pytest.raises(ValueError):
        classify(0, tolerance=-1)


def test_straight_and_clearance():
    r = local(snow=15)
    assert r["braking_constraint"] == r["cornering_constraint"] == State.NOT_APPLICABLE
    assert r["clearance_exposure"] == State.EXCEEDED
    assert r["exceeded_constraint_count"] == 0 and r["applicable_constraint_count"] == 2
    assert local(snow=14)["clearance_exposure"] == State.WITHIN_CONSTRAINT
    assert local(snow=None)["clearance_exposure"] == State.UNKNOWN


def test_braking_does_not_use_arbitrary_stopping_distance():
    assert local(-21.99)["braking_constraint"] == State.WITHIN_CONSTRAINT
    assert local(-22)["braking_constraint"] == State.EXCEEDED
    assert local(-30)["braking_constraint"] == State.EXCEEDED
    assert local(-30, mu=None)["braking_constraint"] == State.UNKNOWN


def test_lateral_and_combined():
    r = local(12, 0.01)
    assert r["cornering_constraint"] == State.WITHIN_CONSTRAINT
    assert r["combined_constraint"] == State.EXCEEDED
    assert local(curve=0.03)["cornering_constraint"] == State.EXCEEDED
    assert local(curve=0.03, mu=None)["unknown_constraint_count"] == 3
