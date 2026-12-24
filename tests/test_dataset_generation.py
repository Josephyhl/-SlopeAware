from dataclasses import replace
from pathlib import Path

import pandas as pd

from slopeaware.dataset.checkpoint import clean
from slopeaware.dataset.configuration import load_config
from slopeaware.dataset.features import extract
from slopeaware.dataset.pipeline import execute, pool
from slopeaware.dataset.sampling import make_plan, surface_profile, weather_history
from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.surface.state import SurfaceState


def settings():
    return load_config(Path(__file__).parents[1] / "configs/dataset_pilot.json") | dict(
        roads=2, per_road=2, configurations=4, samples=17, minimum_evaluable=12
    )


def test_parallel_and_serial():
    cfg = settings()
    plan, roads = make_plan(cfg)
    a = execute(cfg, plan, roads, None)
    with pool(2) as executor:
        b = execute(cfg | {"mc_batch_size": 3}, plan[::-1], roads, executor)

    def comparable(rows):
        assert all(r["metadata"]["quality"] != "failed" for r in rows)
        return clean(
            {r["scenario_id"]: [r[k] for k in ("features", "targets", "metadata")] for r in rows}
        )

    assert comparable(a) == comparable(b)


def test_cutoff_prevents_leakage():
    cfg = settings()
    plan, roads = make_plan(cfg)
    row = plan[0] | dict(maintenance="none", weather_family="clear_cold", material="asphalt")
    w, events, _ = weather_history(row, cfg)
    surface, _ = surface_profile(row, (), w, events)
    end = w.timestamp[-4]
    future = replace(w, air_temperature_c=[*w.air_temperature_c[:-3], 25, 23, 30])
    states = {0: SurfaceState.dry(end, -5)}

    def features(weather, obs):
        s = replace(surface, intervals=(replace(surface.intervals[0], observation=obs),))
        return pd.Series(extract(row, roads[row["road_id"]], s, weather, end, states))

    obs = MaintenanceObservation(True, hours_since_plowing=1, observation_time=w.timestamp[-1])
    pd.testing.assert_series_equal(features(w, MaintenanceObservation()), features(future, obs))
