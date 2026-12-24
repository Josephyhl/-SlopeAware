from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from slopeaware.friction.features import friction_features
from slopeaware.friction.model import friction_profile
from slopeaware.friction.parameters import DIRECTIONS
from slopeaware.friction.tires import TireConfiguration
from slopeaware.simulation.friction import analytical_route, spatial_cases


@pytest.mark.parametrize("key,mean,coverage", [("E", 0.49, 1.0), ("E_gap", 480 / 900, 0.9)])
def test_weighted_features(key, mean, coverage):
    parts, r = friction_features(*analytical_route(key), segment_length_m=73)
    assert r["total_distance_m"] == 1000
    for d in ("traction", "braking"):
        assert r["avg_mu_" + d] == pytest.approx(mean)
        assert r[f"known_{d}_coverage_ratio"] == coverage
        assert r["unknown_" + d + "_distance_m"] == pytest.approx(1000 * (1 - coverage))
    assert (
        r["min_mu_traction"]
        == r["p05_mu_traction"]
        == r["p10_mu_traction"]
        == (0.1 if key == "E" else 0.3)
    )
    assert r["max_mu_traction"] == 0.6
    assert np.isnan(r["avg_mu_lateral"]) and r["unknown_lateral_distance_m"] == 1000
    assert sum(p["length_m"] for p in parts) == 1000 and parts[-1]["length_m"] == 51
    assert parts[9]["avg_mu_traction"] == pytest.approx((43 * 0.6 + 30 * 0.3) / 73)
    weights = [700, 200, 100 if key == "E" else 0]
    assert r["std_mu_traction"] == pytest.approx(
        np.sqrt(np.average((np.array([0.6, 0.3, 0.1]) - mean) ** 2, weights=weights))
    )


def test_intersections_and_stop():
    for suffix in ("", "_down"):
        a, b = [friction_features(*analytical_route(key + suffix))[1] for key in ("F1", "F2")]
        for key in (
            "avg_mu_traction",
            "std_mu_traction",
            "min_mu_traction",
            "max_mu_traction",
            "p05_mu_traction",
            "p10_mu_traction",
        ):
            assert a[key] == pytest.approx(b[key])
        assert a["avg_mu_traction"] == pytest.approx(0.59)
        assert a["p05_mu_traction"] == 0.60
        for key in ["min_lateral_friction_on_sharp_curve", "min_friction_at_stop"] + (
            ["min_braking_on_steep_downhill"]
            if suffix
            else ["min_traction_on_steep_uphill", "min_traction_at_uphill_stop"]
        ):
            assert (a[key], b[key]) == (0.10, 0.60)
    parts, _ = friction_features(*analytical_route("F1"))
    assert parts[9]["stop_count"] == 0 and parts[10]["stop_count"] == 1
    assert np.isnan(parts[9]["min_friction_at_stop"])


def test_spatial_invariants():
    for key, args in spatial_cases():
        rows = args[0]
        parts, route = friction_features(*args, segment_length_m=73)
        for direction in DIRECTIONS:
            for record in [*parts, route]:
                length = record.get("length_m", 1000)
                coverage = record[f"known_{direction}_coverage_ratio"]
                assert 0 <= coverage <= 1
                assert coverage * length + record[
                    f"unknown_{direction}_distance_m"
                ] == pytest.approx(length)
        if key.startswith("G_"):
            assert [i.state.total_snow_depth_cm for i in rows] == pytest.approx([4, 8.8, 12])
            assert [i.start_distance_m for i in rows] == [0, 700, 900]
            assert route["known_traction_coverage_ratio"] == 1
            assert route["avg_friction_uncertainty_width"] == pytest.approx(
                0.6 * route["avg_mu_traction"]
            )
            assert route["avg_mu_traction"] == pytest.approx(
                sum((i.end_distance_m - i.start_distance_m) * i.estimate.mu_traction for i in rows)
                / 1000
            )


def test_missing_states_and_inconsistent_profiles():
    intervals, road, p, g = analytical_route("E")
    rows = friction_profile(
        "X", road, {}, TireConfiguration("winter"), intervals[0].state.timestamp, mode="synthetic"
    )
    _, r = friction_features(rows, road, p, g)
    assert r["unknown_traction_distance_m"] == 1000
    assert np.isnan(r["min_friction_at_stop"])
    assert r["unknown_traction_stop_count"] == 1
    with pytest.raises(ValueError):
        friction_features(intervals[:-1], road, p, g)
    with pytest.raises(ValueError):
        friction_features([replace(rows[0], start_distance_m=0.5)], road, p, g)
    with pytest.raises(ValueError):
        friction_profile(
            "X",
            road,
            {0: intervals[0].state},
            TireConfiguration("winter"),
            intervals[0].state.timestamp + pd.Timedelta(hours=1),
        )


def test_csv_roundtrip(tmp_path):
    demo = run_path(str(Path(__file__).parents[1] / "scripts/demo_friction.py"))
    demo["export"](tmp_path)
    folder = tmp_path / "data/processed"
    table = pd.read_csv(folder / "friction_tire_comparison.csv")
    unsupported = table[table["mode"] == "evidence_only"]
    assert len(unsupported) == 53 and unsupported.mu_traction.isna().all()
    assert table.scenario_id.is_unique
    assert table[table.mu_traction.notna()].calibration_status.eq("synthetic").all()
    raw = pd.read_csv(folder / "friction_profiles.csv")
    assert raw.query("scenario_id=='E_gap'").iloc[-1].isna().mu_traction
    assert raw.analysis_time.str.endswith("+00:00").all()
    assert len(pd.read_csv(folder / "friction_uncertainty.csv")) == 10000


def test_additional_state_boundary_and_gap_coverage():
    intervals, road, p, g = analytical_route("E")
    first = intervals[0]
    rows = friction_profile(
        "X",
        road,
        {0: first.state, 512.25: intervals[2].state},
        TireConfiguration("all_season"),
        first.state.timestamp,
        mode="synthetic",
    )
    assert rows[0].end_distance_m == rows[1].start_distance_m == 512.25
    assert rows[0].estimate != rows[1].estimate
    _, features = friction_features(*analytical_route("E_gap"))
    assert features["traction_on_steep_uphill_coverage_ratio"] == 1
    assert np.isnan(features["braking_on_steep_downhill_coverage_ratio"])
