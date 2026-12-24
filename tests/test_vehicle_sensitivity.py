from dataclasses import replace
from math import isnan

import numpy as np
import pytest

from slopeaware.simulation.snow_resistance import BACKGROUND, UNDER, point, snow
from slopeaware.simulation.vehicle import BASE, winter_road, winter_run
from slopeaware.vehicle.sensitivity import SnowSite, sample_snow, sweep
from slopeaware.vehicle.uncertainty import statistics


def test_mass_assumptions():
    masses = (1000, 1500, 2000, 2500)
    scaled = [point(mass_kg=m) for m in masses]
    fixed = [point(mass_kg=m, constant_n=200) for m in masses]
    assert all(r["normalized_traction_margin"] == 0 for r in scaled)
    assert np.all(np.diff([r["normalized_traction_margin"] for r in fixed]) > 0)
    assert all(r["snow_resistance_n"] == 200 for r in fixed)


def test_derivatives_and_zero_reference():
    rows = list(sweep(point, {"fresh_cm": 5}, "fresh_cm", [0, 5, 10, 15]))
    for r in rows:
        assert r["local_sensitivity"] == pytest.approx(-0.002)
    assert rows[1]["normalized_sensitivity"] == pytest.approx(-1)
    assert rows[2]["absolute_change"] == pytest.approx(0.01)
    assert rows[2]["relative_change"] == pytest.approx(-1)
    assert isnan(rows[2]["normalized_sensitivity"])
    assert all(isnan(r["relative_change"]) for r in sweep(point, {}, "fresh_cm", [0, 10]))
    with pytest.raises(ValueError):
        list(sweep(point, {}, "fresh_cm", [0, 0]))


def test_two_axes():
    grid = list(sweep(point, {}, "fresh_cm", [0, 10, 30], second=("grade", [0, 12, 25])))
    assert len(grid) == 9
    for r in grid:
        assert r["normalized_traction_margin"] == pytest.approx(
            0.14 - 0.002 * r["input_value"] - r["second_value"] / 100
        )
        assert r["mu_traction"] == 0.2 and r["vehicle_mass_kg"] == 1500


@pytest.mark.parametrize("group", ["tire", "snow", "combined"])
def test_shared_draws(group):
    intervals, _ = winter_run(winter_road())
    s = SnowSite(snow(14, 6), intervals[0].estimate, 12, 0)

    def run():
        return sample_snow(
            BASE,
            [s, s, replace(s, state=snow(41))],
            5,
            BACKGROUND,
            UNDER,
            group,
            seed=123,
            samples=100,
        )

    a, b, edge = run()
    repeat = run()[0]
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key], repeat[key])
    assert (np.ptp(a["snow_resistance_n"]) == 0) == (group == "tire")
    assert (np.ptp(a["available_traction_force_n"]) == 0) == (group == "snow")
    stats = statistics(a)
    assert stats["normalized_traction_margin_std"] > 0
    assert stats["normalized_traction_margin_mean"] == pytest.approx(
        a["normalized_traction_margin"].mean()
    )
    assert statistics(edge)["unknown_scenario_fraction"] > 0
