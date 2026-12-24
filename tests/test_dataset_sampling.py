import json
from pathlib import Path

import numpy as np
import pytest

from slopeaware.dataset.configuration import fingerprint, load_config, validate_config
from slopeaware.dataset.sampling import make_plan, surface_profile, weather_history

CONFIG = Path(__file__).parents[1] / "configs/dataset_pilot.json"


@pytest.mark.parametrize(
    "change",
    [
        {"workers": 0},
        {"roads": 1},
        {"batch_size": 0},
        {"minimum_coverage": 1.1},
        {"fractions": [0.7, 0.3, 0.3]},
        {"minimum_evaluable": 2100},
        {"stop_count": [0, 1.5]},
        {"seed": -10},
        {"spacing_m": float("inf")},
        {"resistance": "invalid"},
    ],
)
def test_configuration(change):
    with pytest.raises(ValueError):
        validate_config(load_config(CONFIG) | change)


def test_plan_reproducibility():
    cfg = load_config(CONFIG) | dict(roads=20, per_road=2, configurations=40)
    other = cfg | dict(batch_size=3, workers=1, mc_batch_size=9)
    a, roads = make_plan(cfg)
    b, _ = make_plan(other)
    assert a == b and fingerprint(cfg) == fingerprint(other)
    assert len(roads) == len({r["geometry_hash"] for r in a}) == 20
    assert len({r["scenario_id"] for r in a}) == len({r["simulation_seed"] for r in a}) == 40
    assert [sum(r["design"] == k for r in a) for k in ("diverse", "challenge", "stress")] == [
        28,
        8,
        4,
    ]
    assert fingerprint(cfg | dict(seed=43)) != fingerprint(cfg)
    for row in a:
        g, p, stops = roads[row["road_id"]]
        assert np.isclose(g.distance_m[-1], p.distance_m[-1])
        assert list(stops) == json.loads(row["stop_positions"])
        assert row["rejection_count"] == len(json.loads(row["rejections"]))


def test_weather_maintenance_replay():
    c = load_config(CONFIG) | dict(roads=2, per_road=1, configurations=2)
    row = make_plan(c)[0][0] | dict(
        weather_family="light_snowfall",
        material="asphalt_gravel",
        transition_m=100,
        maintenance="multiple",
    )
    weather, events, original = weather_history(row, c)
    assert original == weather_history(row, c)[2]
    assert original != weather_history(row | dict(weather_seed=8), c)[2]
    s, trace = surface_profile(row, (), weather, events)
    assert len(json.loads(trace)[0]) == 3
    assert s.intervals[0].end_distance_m == s.intervals[1].start_distance_m == 100
    assert not s.intervals[1].observation.is_plowed
    assert s.intervals[1].attributes.is_private
