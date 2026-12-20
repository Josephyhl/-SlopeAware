from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.simulation.weather import controlled_experiments, generate_weather
from slopeaware.weather.events import detect_events
from slopeaware.weather.features import maintenance_features, weather_features
from slopeaware.weather.profile import WeatherProfile


def test_irregular_and_partial_windows():
    stamps = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:30", "2025-01-01 04:00"], utc=True)
    p = WeatherProfile(
        stamps,
        [-2, -0.5, 2],
        snowfall_rate_cm_h=[np.nan, 2, 1],
        relative_humidity_pct=[np.nan, 20, 60],
        solar_radiation_w_m2=[np.nan, 200, 0],
    )
    f = weather_features(p, stamps[-1])
    assert f["snowfall_last_3h_cm"] == 3.5
    assert f["snowfall_last_1h_cm"] == 1
    assert np.isnan(f["snowfall_last_6h_cm"])
    assert f["snowfall_last_6h_coverage_ratio"] == pytest.approx(4 / 6)
    assert f["temperature_change_3h_c"] == 3
    assert f["max_temperature_rise_3h_c"] == 3
    assert f["avg_temperature_c"] == 0
    assert f["temperature_std_c"] == pytest.approx(np.sqrt(4 / 3))
    assert f["avg_humidity_pct"] == 45
    assert f["cumulative_solar_energy_wh_m2"] == 300
    assert f["freezing_degree_hours"] == f["thawing_degree_hours"] == 2


@pytest.mark.parametrize("step", [5, 15, 30, 60])
def test_experiments(step):
    cases, records = controlled_experiments(step)
    end = cases["A"].timestamp[-1]
    stats = {k: weather_features(p, end) for k, p in cases.items()}
    assert end == pd.Timestamp("2025-01-17T05:00Z")
    for key, p in cases.items():
        assert (p.timestamp[1:] - p.timestamp[:-1] == pd.Timedelta(minutes=step)).all()
        f = stats[key]
        assert sum(
            f[f"hours_{side}_freezing"] for side in ("above", "below", "at")
        ) == pytest.approx(48)
        assert all(
            0 <= v <= 1 or np.isnan(v) for k, v in f.items() if k.endswith("_coverage_ratio")
        )
        if key == "I":
            continue
        amounts = [f[f"snowfall_last_{n}h_cm"] for n in (1, 3, 6, 12, 24, 48)]
        assert min(amounts) >= 0 and np.all(np.diff(amounts) >= -1e-12)
        assert f["total_precipitation_lwe_mm"] == pytest.approx(
            f["total_snowfall_cm"] + f["total_rainfall_mm"] + f["total_freezing_rain_mm"]
        )
    a, b, c, d, e, f = [stats[k] for k in "ABCDEF"]
    assert a["total_snowfall_cm"] == a["total_rainfall_mm"] == 0
    assert a["hours_below_freezing"] == 48
    assert a["freezing_degree_hours"] == pytest.approx(240)
    assert b["total_snowfall_cm"] == pytest.approx(12)
    assert b["snowfall_last_3h_cm"] == pytest.approx(6)
    assert b["snowfall_duration_hours"] == pytest.approx(6)
    assert c["total_snowfall_cm"] == pytest.approx(12)
    assert c["snowfall_last_6h_cm"] == 0 and c["hours_since_last_snowfall"] == 36
    assert d["total_rainfall_mm"] == pytest.approx(12)
    assert d["total_snowfall_cm"] == d["thawing_crossing_count"] == 0
    assert d["freezing_crossing_count"] == 1 and d["hours_since_last_freezing_crossing"] == 22.5
    assert d["rainfall_before_freezing_mm"] == pytest.approx(9)
    assert (
        e["thawing_crossing_count"]
        == e["freezing_crossing_count"]
        == e["freeze_thaw_cycle_count"]
        == 2
    )
    assert f["total_freezing_rain_mm"] == pytest.approx(4)
    assert f["total_snowfall_cm"] == f["total_rainfall_mm"] == 0
    for key, amount in [("G1", 2), ("G2", 12), ("H", np.nan)]:
        result = maintenance_features(cases[key], end, records[key])
        assert result["snowfall_since_plowing_cm"] == pytest.approx(amount, nan_ok=True)
        if key != "H":
            assert result["is_plowed"] is True
            assert result["snowfall_since_plowing_cm"] <= stats[key]["total_snowfall_cm"]
    assert stats["I"]["precipitation_coverage_ratio"] == pytest.approx(0.875)
    assert np.isnan(stats["I"]["snowfall_last_48h_cm"])
    assert np.isnan(stats["I"]["total_precipitation_lwe_mm"])
    assert stats["I"]["snowfall_last_6h_cm"] == pytest.approx(12)


def test_maintenance_timing():
    p = controlled_experiments()[0]["B"]
    end = p.timestamp[-1]
    record = MaintenanceObservation(
        True, False, None, 1.25, observation_time=end - pd.Timedelta(hours=1)
    )
    f = maintenance_features(
        p,
        end,
        record,
        salting_time=end - pd.Timedelta(hours=30),
        sanding_time=end - pd.Timedelta(minutes=15),
    )
    assert f["snowfall_since_plowing_cm"] == 4.5
    assert f["freezing_degree_hours_since_plowing"] == 11.25
    assert f["snowfall_since_sanding_cm"] == 0.5
    assert f["snowfall_since_salting_cm"] == 12
    assert f["is_salted"] is False and f["is_sanded"] is None
    old = maintenance_features(p, end, plowing_time=end - pd.Timedelta(hours=60))
    assert np.isnan(old["snowfall_since_plowing_cm"])
    assert old["snowfall_since_plowing_coverage_ratio"] == 0.8
    assert np.isnan(old["freezing_degree_hours_since_plowing"])
    with pytest.raises(ValueError):
        maintenance_features(p, end, plowing_time=end + pd.Timedelta(seconds=1))


def test_no_future_information():
    p = generate_weather("heavy_snowfall")
    cutoff = p.timestamp[-3] + pd.Timedelta(minutes=30)
    temperatures = p.air_temperature_c.copy()
    temperatures[-2:] = [30, -30]
    snow = p.snowfall_rate_cm_h.copy()
    snow[-2:] = 100
    altered = replace(
        p, air_temperature_c=temperatures, snowfall_rate_cm_h=snow, precipitation_rate_mm_h=snow
    )
    before = weather_features(p, cutoff)
    assert np.isnan(before["current_temperature_c"]) and np.isnan(before["snowfall_last_1h_cm"])
    np.testing.assert_equal(before, weather_features(altered, cutoff))
    assert detect_events(p, cutoff) == detect_events(altered, cutoff)
    future = MaintenanceObservation(True, hours_since_plowing=3, observation_time=p.timestamp[-1])
    np.testing.assert_equal(
        maintenance_features(p, cutoff), maintenance_features(altered, cutoff, future)
    )
    assert np.isnan(maintenance_features(p, cutoff, future)["snowfall_since_plowing_cm"])


def test_csv(tmp_path):
    export = run_path(str(Path(__file__).parents[1] / "scripts/demo_weather.py"))["export"]
    export(*controlled_experiments(), tmp_path)
    raw = pd.read_csv(tmp_path / "data/raw/synthetic_weather_profiles.csv")
    gap = raw[raw.scenario_id == "I"].iloc[31:37]
    assert gap.precipitation_rate_mm_h.isna().all() and gap.precipitation_type.eq("unknown").all()
    assert raw.timestamp.str.endswith("+00:00").all()
    events = pd.read_csv(tmp_path / "data/raw/synthetic_weather_events.csv")
    assert events.loc[events.kind == "snow", "snow_fraction"].eq(1).all()
    actions = pd.read_csv(
        tmp_path / "data/processed/weather_maintenance_features.csv", na_values="unknown"
    )
    assert np.isnan(actions.set_index("scenario_id").loc["H", "snowfall_since_plowing_cm"])
