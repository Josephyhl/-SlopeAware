from math import isnan

import numpy as np
import pytest

from slopeaware.risk.aggregation import aggregate
from slopeaware.risk.monte_carlo import summarize
from slopeaware.simulation.accessibility import fixture


def test_overlapping_union():
    result = fixture("E")[1]
    row = result.trials.iloc[0]
    assert row.traction_exceeded_distance_m == row.cornering_exceeded_distance_m == 100
    assert row.any_exceeded_distance_m == row.max_continuous_exceeded_distance_m == 150
    assert row.exceeded_distance_ratio == 0.3
    assert row.first_exceedance_distance_m == row.longest_start_m == 100
    assert row.longest_end_m == 250
    assert result.route["route_exceedance_rate"] == 1
    assert result.route["most_exceeded_interval_m"] == 100


def test_identification_bounds():
    result = fixture("F")[1]
    assert list(result.trials.outcome) == [
        "full_non_exceedance",
        "full_exceedance",
        "unresolved",
        "partial_exceedance",
    ]
    r = result.route
    assert r["route_evaluable_sample_count"] == 2
    assert r["confirmed_exceedance_count"] == 2 and r["unresolved_count"] == 1
    assert r["route_exceedance_rate"] == r["lower_bound"] == 0.5
    assert r["upper_bound"] == 0.75
    assert r["confirmed_case_rate"] == pytest.approx(2 / 3)
    assert r["distance_coverage_ratio"] == 0.5


def point_fixture(stops):
    ok = np.zeros((1, 2))
    states = dict(
        traction=ok,
        cornering=ok,
        braking=ok,
        combined=ok,
        clearance=ok + 1,
        no_finite_stop=ok,
        stop_locations=[2, 3],
    )
    batch = aggregate([0, 2, 5], states, stops, ok, ok)
    return summarize([0, 2, 5], None if stops is None else [2, 3], [batch])


def test_point_event_has_zero_length():
    r = point_fixture(np.array([[1, 1]]))
    assert r.route["hill_start_exceedance_rate"] == r.route["route_exceedance_rate"] == 1
    assert r.trials.first_exceedance_distance_m[0] == r.route["most_exceeded_stop_m"] == 2
    assert r.trials.any_exceeded_distance_m[0] == 0
    assert r.route["expected_max_continuous_exceeded_distance_m"] == 0
    clear = point_fixture(np.array([[0, 0]]))
    assert clear.route["clearance_exposure_rate"] == 1 and clear.route["route_exceedance_rate"] == 0


def test_unknown_inventory():
    r = point_fixture(None).route
    assert isnan(r["route_exceedance_rate"])
    assert r["lower_bound"] == 0 and r["upper_bound"] == 1
    assert r["hill_start_unknown_sample_count"] == 1
    assert not r["hill_start_not_applicable"]
