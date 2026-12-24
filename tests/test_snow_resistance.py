from dataclasses import replace
from math import inf, isnan, nan

import numpy as np
import pytest

from slopeaware.simulation.snow_resistance import DEPTH, UNDER, snow
from slopeaware.surface.state import SurfaceState
from slopeaware.vehicle.snow_resistance import SnowModel, bulk_density, estimate_snow


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "auto"),
        ("reference_cm", 0),
        ("max_depth_cm", -1),
        ("p_fresh", 0),
        ("p_packed", -1),
        ("k_fresh", inf),
        ("k_packed", -1),
        ("p_underbody", nan),
        ("k_underbody", -0.1),
        ("spread", 1.1),
        ("start_factor", -1),
    ],
)
def test_invalid_model(field, value):
    with pytest.raises(ValueError):
        replace(DEPTH, **{field: value})


def test_linear_snow():
    for h, n in zip((0, 2, 5, 10, 15, 20, 30), (0, 40, 100, 200, 300, 400, 600), strict=True):
        r = estimate_snow(snow(h), 10000, None, DEPTH)
        assert r.total_additional_snow_resistance_n == pytest.approx(n)
        assert (
            r.lower_scenario_bound_n
            <= r.total_additional_snow_resistance_n
            <= r.upper_scenario_bound_n
        )
        assert r.undercarriage_resistance_n == 0
        assert isnan(r.snow_clearance_ratio)
    zero = replace(DEPTH, k_fresh=0, k_packed=0)
    assert estimate_snow(snow(10, 10), 10000, 100, zero).total_additional_snow_resistance_n == 0


@pytest.mark.parametrize("p", [0.5, 1, 1.5, 2])
def test_monotonic_power(p):
    model = replace(DEPTH, p_fresh=p, p_packed=p)
    for packed in (True, False):
        forces = [
            estimate_snow(
                snow(0, h) if packed else snow(h), 10000, 100, model
            ).total_additional_snow_resistance_n
            for h in range(31)
        ]
        assert forces[0] == 0 and all(np.diff(forces) > 0)
        assert forces[10] == pytest.approx(150 if packed else 200)
        assert forces[30] == pytest.approx(forces[10] * 3**p)


def test_clearance():
    for gap, n in zip(range(100, 251, 25), (1000, 600, 1000 / 3, 1000 / 7, 0, 0, 0), strict=True):
        r = estimate_snow(snow(20), 10000, gap, UNDER)
        assert r.undercarriage_resistance_n == pytest.approx(n)
        assert r.clearance_excess_mm == max(200 - gap, 0)
        assert r.total_additional_snow_resistance_n == pytest.approx(n + 400)
    assert estimate_snow(snow(20 + 1e-9), 10000, 200, UNDER).undercarriage_resistance_n < 1e-6
    r = estimate_snow(snow(20), 10000, None, UNDER)
    assert isnan(r.undercarriage_resistance_n) and isnan(r.normalized_snow_resistance)
    assert r.snow_displacement_resistance_n == 400


def test_compaction_and_density():
    for state, h, rho in ((snow(12), 12, 100), (snow(0, 4), 4, 300), (snow(6, 2), 8, 150)):
        assert state.fresh_snow_swe_mm + state.packed_snow_swe_mm == 12
        assert state.total_snow_depth_cm == h
        assert bulk_density(state) == rho
    assert isnan(bulk_density(snow(0)))
    assert bulk_density(snow(10, density=200)) == 200
    assert (
        estimate_snow(snow(10, density=200), 10000, 100, DEPTH).snow_displacement_resistance_n
        == 200
    )


def test_unsupported_and_missing():
    for state in (snow(41), SurfaceState.unknown(snow(1).timestamp), None):
        r = estimate_snow(state, 10000, 140, DEPTH)
        assert isnan(r.total_additional_snow_resistance_n)
        assert r.uncertainty_reason
    assert estimate_snow(None, None, None).total_additional_snow_resistance_n == 0
    for mode in ("constant", "evidence_only"):
        r = estimate_snow(snow(10), 10000, 140, SnowModel(mode))
        assert isnan(r.total_additional_snow_resistance_n)
    with pytest.raises(ValueError):
        estimate_snow(snow(2), inf, 140, DEPTH)
    with pytest.raises(ValueError):
        estimate_snow(snow(2), 10000, 140, DEPTH, constant_n=100)
