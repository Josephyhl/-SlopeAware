import numpy as np
import pandas as pd
import pytest

from slopeaware.weather.events import detect_events
from slopeaware.weather.features import weather_features
from slopeaware.weather.profile import WeatherProfile


def history(values):
    return WeatherProfile(
        pd.date_range("2025-01-01", tz="UTC", periods=len(values), freq="h"), values
    )


def test_crossing_interpolation_and_cycle():
    p = history([-3, 1, 0, -1])
    events = detect_events(p, p.timestamp[-1])
    assert events == [
        (p.timestamp[0] + pd.Timedelta(minutes=45), "thawing"),
        (p.timestamp[2], "freezing"),
    ]
    assert weather_features(p, p.timestamp[-1])["freeze_thaw_cycle_count"] == 1


def test_neutral_and_gap():
    p = history([-1, 0, 0, -1, np.nan, 1, 1])
    assert not detect_events(p, p.timestamp[-1])
    f = weather_features(p, p.timestamp[-1])
    assert f["temperature_coverage_ratio"] == pytest.approx(4 / 6)
    assert np.isnan(f["freezing_degree_hours"])
    p = history([-1, 0, 0, 1])
    assert weather_features(p, p.timestamp[-1])["hours_at_freezing"] == 1


def test_filters():
    p = history([-2, -2, 0.2, -0.2, 2, 2, -2, -2])
    end = p.timestamp[-1]
    assert len(detect_events(p, end)) == 4
    assert len(detect_events(p, end, hysteresis_c=0.5)) == 2
    assert len(detect_events(p, end, min_duration_hours=1)) == 2
    assert not detect_events(p, end, threshold_c=3)
    assert not detect_events(p, p.timestamp[4], min_duration_hours=1)
    with pytest.raises(ValueError):
        detect_events(p, end, hysteresis_c=-1)


def test_implicit_gap_breaks_temperature_only():
    stamps = pd.date_range("2025-01-01", tz="UTC", freq="12h", periods=2)
    profile = WeatherProfile(stamps, [-4, 4], rainfall_rate_mm_h=[np.nan, 1])
    result = weather_features(profile, stamps[-1])
    assert not detect_events(profile, stamps[-1])
    assert np.isnan(result["temperature_change_3h_c"])
    assert np.isnan(result["freeze_thaw_cycle_count"])
    assert result["temperature_coverage_ratio"] == 0
    assert result["total_rainfall_mm"] == 12
    allowed = WeatherProfile(stamps, [-4, 4], max_temperature_gap_hours=12)
    assert len(detect_events(allowed, stamps[-1])) == 1
