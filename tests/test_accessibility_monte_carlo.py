from dataclasses import replace
from math import sqrt

import pandas as pd
import pytest

from slopeaware.risk.monte_carlo import Settings
from slopeaware.simulation.accessibility import control, winter_case
from slopeaware.simulation.vehicle import winter_road


@pytest.mark.parametrize("seed", [42, 103, 917])
@pytest.mark.parametrize("label,p", [("C", 0.2), ("D1", 0.2), ("D2", 0.36)])
def test_analytical(seed, label, p):
    cfg = Settings(random_seed=seed)
    r = control(label, cfg).run()
    assert abs(r.route["route_exceedance_rate"] - p) < 4 * sqrt(p * (1 - p) / cfg.n_samples)
    for marginal in r.segments.interval_exceedance_rate:
        assert abs(marginal - 0.2) < 4 * sqrt(0.16 / cfg.n_samples)
    if label == "D1":
        assert set(r.trials.any_exceeded_distance_m) <= {0, 100}
    if label == "D2":
        assert 50 in r.trials.any_exceeded_distance_m.values


def test_nested_and_independent_batches():
    cfg = Settings(n_samples=184, batch_size=63)
    short = control("D2", cfg).run()
    long = control("D2", replace(cfg, n_samples=300, batch_size=100)).run()
    pd.testing.assert_frame_equal(short.trials, long.trials.iloc[:184])


def test_reproducible_winter():
    case = winter_case(winter_road(), config=Settings(n_samples=137, batch_size=21))
    first = case.run()
    second = replace(case, config=replace(case.config, batch_size=100)).run()
    pd.testing.assert_frame_equal(first.trials, second.trials)
    pd.testing.assert_frame_equal(first.segments, second.segments)
    assert (first.trials.any_exceeded_distance_m <= 1000).all()
    assert first.route["lower_bound"] == first.route["upper_bound"]
    assert first.route["route_exceedance_rate"] == first.trials.route_exceeded.mean()
    assert first.route["route_exceedance_rate"] != pytest.approx(
        first.segments.interval_exceedance_rate.mean()
    )
    assert first.stops.distance_m.tolist() == [700, 950]


@pytest.mark.parametrize(
    "option",
    [
        dict(n_samples=0),
        dict(batch_size=-1),
        dict(uncertainty="bad"),
        dict(random_seed=-1),
        dict(frequency=1.5),
    ],
)
def test_invalid_settings(option):
    with pytest.raises(ValueError):
        Settings(**option)
