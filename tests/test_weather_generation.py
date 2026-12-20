from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from slopeaware.simulation.weather import SCENARIOS, PrecipitationEvent, generate_weather
from slopeaware.weather.profile import WeatherProfile


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenarios(scenario):
    p = generate_weather(scenario, duration_hours=12.25, sampling_interval_minutes=30)
    assert p.timestamp[-1] - p.timestamp[0] == pd.Timedelta(hours=12.25)
    assert p.metadata["scenario"] == scenario
    np.testing.assert_equal(
        p.air_temperature_c,
        generate_weather(
            scenario, duration_hours=12.25, sampling_interval_minutes=30
        ).air_temperature_c,
    )
    np.testing.assert_allclose(
        p.precipitation_rate_mm_h,
        p.rainfall_rate_mm_h
        + p.snowfall_rate_cm_h * 10 / p.snow_to_liquid_ratio
        + p.freezing_rain_rate_mm_h,
    )
    valid = np.isfinite(p.wind_speed_mps)
    assert np.all(p.wind_gust_mps[valid] >= p.wind_speed_mps[valid])


def test_daily_and_seed():
    p = generate_weather(temperature_noise_scale=0)
    np.testing.assert_allclose(p.air_temperature_c[:25], p.air_temperature_c[24:])
    assert p.air_temperature_c.argmax() == 14
    assert p.solar_radiation_w_m2[1] == 0 < p.solar_radiation_w_m2[12]
    assert not np.allclose(
        generate_weather().air_temperature_c, generate_weather(random_seed=1).air_temperature_c
    )


@pytest.mark.parametrize("day,hours", [("2025-03-09", [0, 1, 3, 4]), ("2025-11-02", [0, 1, 1, 2])])
def test_dst(day, hours):
    start = pd.Timestamp(day, tz="America/New_York")
    p = generate_weather(start_time=start, duration_hours=3)
    assert str(p.timestamp.tz) == "UTC"
    assert list(p.local_time().hour) == hours
    assert p.timestamp[-1] - p.timestamp[0] == pd.Timedelta(hours=3)


def test_time_validation():
    for times in [
        [datetime(2025, 1, 1), datetime(2025, 1, 2)],
        ["2025-01-01T00:00Z"] * 2,
        ["2025-01-02T00:00Z", "2025-01-01T00:00Z"],
    ]:
        with pytest.raises(ValueError):
            WeatherProfile(times, [0, 1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"air_temperature_c": [-4, np.inf]},
        {"wind_speed_mps": [1, 1], "wind_gust_mps": [1, 0]},
        {"relative_humidity_pct": [0, 101]},
        {"cloud_cover_pct": [0, -1]},
        {"snowfall_rate_cm_h": [0, -1]},
        {"visibility_m": [-1, 2]},
        {"solar_radiation_w_m2": [1]},
        {"precipitation_type": ["snow", "rain"]},
        {"precipitation_rate_mm_h": [0, 1]},
    ],
)
def test_invalid_weather(kwargs):
    with pytest.raises(ValueError):
        replace(generate_weather(duration_hours=1), **kwargs)


def test_partition_and_boundaries():
    p = generate_weather(
        events=(
            PrecipitationEvent(0.25, 1, 4, "mixed", 0.5, 0.25),
            PrecipitationEvent(1.25, 0.5, 1, "snow"),
        ),
        snow_to_liquid_ratio=20,
        duration_hours=2.25,
    )
    assert list(p.precipitation_type) == [
        "unknown",
        "none",
        "mixed",
        "mixed",
        "snow",
        "none",
        "none",
    ]
    assert p.snowfall_rate_cm_h[2] == 4
    assert p.rainfall_rate_mm_h[2] == p.freezing_rain_rate_mm_h[2] == 1
    assert p.snowfall_rate_cm_h[4] == 2
    with pytest.raises(ValueError):
        generate_weather(
            events=(PrecipitationEvent(0, 2, 1, "snow"), PrecipitationEvent(1, 2, 1, "rain"))
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sampling_interval_minutes": 0},
        {"duration_hours": -1},
        {"humidity_range": (1, 101)},
        {"missing_data_rate": 1.1},
        {"snow_to_liquid_ratio": 0},
    ],
)
def test_settings(kwargs):
    with pytest.raises(ValueError):
        generate_weather(**kwargs)
