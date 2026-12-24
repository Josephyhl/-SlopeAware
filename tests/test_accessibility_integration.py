from dataclasses import replace
from math import isnan

import numpy as np
import pandas as pd
import pytest

from slopeaware.risk.monte_carlo import Settings, historical_targets, simulate
from slopeaware.simulation.accessibility import asphalt, cases, control, straight, winter_case
from slopeaware.simulation.vehicle import BASE, winter_road, winter_run
from slopeaware.simulation.weather import START, PrecipitationEvent, generate_weather
from slopeaware.surface.state import SurfaceParameters, SurfaceState
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.snow_resistance import SnowModel


@pytest.mark.parametrize(
    "key,rate,length", [("A", 0, 0), ("B", 1, 50), ("J1", 1, 10), ("J2", 1, 300)]
)
def test_deterministic_routes(key, rate, length):
    r = control(key, Settings(n_samples=20)).run().route
    assert (
        r["traction_exceedance_rate"]
        == r["combined_exceedance_rate"]
        == r["route_exceedance_rate"]
        == rate
    )
    assert r["route_coverage_ratio"] == 1
    assert r["expected_exceeded_distance_m"] == length
    assert r["hill_start_not_applicable"] and isnan(r["hill_start_exceedance_rate"])


def test_generated_cases():
    inputs = {c.name: c for c in cases(Settings(n_samples=15))}
    assert len([k for k in inputs if k.startswith("I_")]) == 25
    for speed in (20, 30, 40):
        a, b = (inputs[f"G_{key}_{speed}"] for key in ("D", "E"))
        assert a.config == b.config
        d, e = a.run(), b.run()
        np.testing.assert_allclose(d.segments.curvature_per_m, e.segments.curvature_per_m)
        assert d.segments.grade_pct.max() == pytest.approx(e.segments.grade_pct.max())
        for r in (d, e):
            for key in ("rate", "coverage_ratio"):
                assert r.summary[key].dropna().between(0, 1).all()
    depth = {
        k: c.inputs[1][0].state.total_snow_depth_cm for k, c in inputs.items() if k.startswith("H_")
    }
    assert depth["H_one_hour"] < depth["H_twelve_hours"]
    assert depth["H_unknown_no_action"] == depth["H_none"]
    assert depth["H_unknown_late_action"] == depth["H_one_hour"]


def test_scalar_equivalence():
    road = winter_road()
    case = winter_case(road, config=Settings(n_samples=2, uncertainty="none"))
    result = case.run()
    _, (rows, _, summary, stops) = winter_run(
        road, parameters=case.parameters, snow_model=case.model
    )
    assert result.route["expected_min_traction_margin"] == pytest.approx(
        summary["min_normalized_traction_margin"]
    )
    assert result.route["expected_max_combined_utilization"] == pytest.approx(
        summary["max_combined_utilization"]
    )
    assert len(result.segments) == len(rows)
    np.testing.assert_array_equal(
        result.segments.start_distance_m, [r["start_distance_m"] for r in rows]
    )
    np.testing.assert_array_equal(
        result.stops.stop_exceedance_rate, [r["hill_start_margin_normalized"] < 0 for r in stops]
    )


def test_evidence_and_missing_clearance():
    road = winter_road()
    intervals, _ = winter_run(road, mode="evidence_only")
    r = simulate(
        BASE,
        intervals,
        *road[:4],
        5,
        snow_model=SnowModel("evidence_only"),
        config=Settings(n_samples=10, uncertainty="none"),
    )
    assert isnan(r.route["route_exceedance_rate"])
    assert r.route["unresolved_count"] == 10
    case = winter_case(road, config=Settings(n_samples=10))
    vehicle = replace(BASE, ground_clearance_mm=None)
    missing = replace(case, inputs=(vehicle, *case.inputs[1:])).run()
    assert missing.route["route_coverage_ratio"] == 0
    assert missing.route["clearance_unknown_sample_count"] == 10
    off = replace(case, model=SnowModel())
    off = replace(off, inputs=(vehicle, *case.inputs[1:])).run()
    assert off.route["route_coverage_ratio"] == 1
    assert isnan(off.route["clearance_exposure_rate"])


def test_historical_cutoff():
    w = generate_weather(duration_hours=4, events=(PrecipitationEvent(0, 2, 2, "snow"),))
    cutoff = w.timestamp[2]
    future = replace(w, air_temperature_c=[*w.air_temperature_c[:3], 20, 25])
    geometry, profile = straight([(100, 12)])

    def run(weather):
        return historical_targets(
            BASE,
            "history",
            asphalt(100),
            profile,
            geometry,
            weather,
            cutoff,
            {
                0: SurfaceState.dry(
                    START, -5, SurfaceParameters(hourly_compaction_fraction=0, solar_absorptivity=0)
                )
            },
            5,
            mode="synthetic",
            parameters=Assumptions(0.6, 0.012, rolling_basis="background"),
            snow_model=SnowModel("synthetic_depth"),
            config=Settings(n_samples=100),
        )

    before = run(w)
    after = run(future)
    assert before.route["route_coverage_ratio"] == 1
    pd.testing.assert_frame_equal(before.trials, after.trials)
    pd.testing.assert_frame_equal(before.segments, after.segments)
