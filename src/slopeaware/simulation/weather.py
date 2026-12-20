"""Illustrative weather inputs only. All coefficients are configurable simulation assumptions."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.weather.profile import RATES, VARIABLES, WeatherProfile, utc

START = datetime(2025, 1, 15, tzinfo=ZoneInfo("America/New_York"))
# Baseline C, temperature pattern, precipitation type, LWE mm/h
SCENARIOS = {
    "clear_cold": (-6, "daily", "none", 0),
    "clear_warm": (7, "daily", "none", 0),
    "light_snowfall": (-5, "daily", "snow", 0.5),
    "heavy_snowfall": (-5, "daily", "snow", 3),
    "prolonged_snowfall": (-6, "daily", "snow", 1),
    "intermittent_snowfall": (-5, "daily", "snow", 1),
    "rainfall": (6, "daily", "rain", 2),
    "freezing_rain": (-2, "constant", "freezing_rain", 1),
    "rain_then_freeze": (3, "cold_front", "rain", 2),
    "snow_then_warming": (-4, "rapid_increase", "snow", 1),
    "daytime_thaw_nighttime_freeze": (0, "daily", "none", 0),
    "repeated_freeze_thaw": (0, "repeated", "none", 0),
    "rapid_temperature_drop": (4, "rapid_drop", "none", 0),
    "mixed_precipitation": (0, "constant", "mixed", 2),
    "windy_snowstorm": (-6, "daily", "snow", 2),
    "partially_unknown_weather": (-5, "daily", "snow", 1),
}


@dataclass(frozen=True)
class PrecipitationEvent:
    """Elapsed start and duration in hours. Intensity is mm/h LWE.

    Mixed events use snow and freezing-rain LWE fractions; the balance is ordinary rain.
    """

    start_hour: float
    duration_hours: float
    intensity_mm_h: float
    kind: str
    snow_fraction: float = 0.5
    freezing_rain_fraction: float = 0

    def __post_init__(self):
        if not np.isfinite(
            [
                self.start_hour,
                self.duration_hours,
                self.intensity_mm_h,
                self.snow_fraction,
                self.freezing_rain_fraction,
            ]
        ).all() or (
            self.start_hour < 0
            or self.duration_hours <= 0
            or self.intensity_mm_h <= 0
            or self.kind not in ("rain", "snow", "mixed", "freezing_rain")
        ):
            raise ValueError("Invalid precipitation event")
        if self.kind != "mixed":
            object.__setattr__(self, "snow_fraction", float(self.kind == "snow"))
            object.__setattr__(self, "freezing_rain_fraction", float(self.kind == "freezing_rain"))
        if self.kind == "mixed" and not (
            0 < self.snow_fraction < 1
            and 0 <= self.freezing_rain_fraction <= 1 - self.snow_fraction
        ):
            raise ValueError("Invalid mixed partition")


def generate_weather(
    scenario: str = "clear_cold",
    *,
    start_time: datetime = START,
    duration_hours: float = 48,
    sampling_interval_minutes: float = 60,
    random_seed: int = 42,
    local_timezone: str = "America/New_York",
    baseline_temperature_c: float | None = None,
    daily_temperature_amplitude_c: float = 4,
    temperature_noise_scale: float = 0.3,
    temperature_pattern: str | None = None,
    temperature_knots: tuple[tuple[float, float], ...] | None = None,
    temperature_change_c: float = 10,
    transition_hours: float = 4,
    precipitation_event_count: int | None = None,
    precipitation_event_duration: float | None = None,
    precipitation_intensity: float | None = None,
    events: tuple[PrecipitationEvent, ...] | None = None,
    wind_speed_range: tuple[float, float] | None = None,
    humidity_range: tuple[float, float] = (40, 100),
    snow_to_liquid_ratio: float = 10,
    missing_data_rate: float | None = None,
    daylight_hours: tuple[float, float] = (7, 17),
    peak_solar_w_m2: float = 500,
    cloud_attenuation: float = 0.8,
    wet_cloud_boost_pct: float = 45,
    wet_humidity_boost_pct: float = 20,
    visibility_m: float = 15000,
    wet_visibility_factor: float = 0.4,
    gust_increment_mps: float = 5,
    cloud_range: tuple[float, float] = (5, 45),
    correlation_hours: float = 3,
) -> WeatherProfile:
    """Generate interval averages by midpoint sampling, with hourly-scale random anchors.

    Explicit events replace the scenario schedule. Temperature knots are (elapsed hour, C).
    """
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")
    baseline, pattern, kind, intensity = SCENARIOS[scenario]
    duration = duration_hours
    baseline = baseline if baseline_temperature_c is None else baseline_temperature_c
    pattern = temperature_pattern or pattern
    if missing_data_rate is None:
        missing_data_rate = 0.15 if scenario == "partially_unknown_weather" else 0
    if wind_speed_range is None:
        wind_speed_range = (10, 20) if scenario == "windy_snowstorm" else (1, 6)
    sunrise, sunset = daylight_hours
    if not np.isfinite(
        [
            duration,
            sampling_interval_minutes,
            temperature_noise_scale,
            baseline,
            daily_temperature_amplitude_c,
            temperature_change_c,
            transition_hours,
            correlation_hours,
            *wind_speed_range,
            *humidity_range,
            *cloud_range,
            peak_solar_w_m2,
            wet_cloud_boost_pct,
            wet_humidity_boost_pct,
            visibility_m,
            gust_increment_mps,
            snow_to_liquid_ratio,
        ]
    ).all() or not (
        min(
            duration,
            sampling_interval_minutes,
            transition_hours,
            correlation_hours,
            snow_to_liquid_ratio,
        )
        > 0
        and min(
            temperature_noise_scale,
            daily_temperature_amplitude_c,
            peak_solar_w_m2,
            visibility_m,
            gust_increment_mps,
        )
        >= 0
        and 0 <= missing_data_rate <= 1
        and 0 <= sunrise < sunset <= 24
        and 0 <= cloud_attenuation <= 1
        and 0 <= wet_visibility_factor <= 1
        and 0 <= wind_speed_range[0] <= wind_speed_range[1]
        and 0 <= humidity_range[0] <= humidity_range[1] <= 100
        and 0 <= cloud_range[0] <= cloud_range[1] <= 100
    ):
        raise ValueError("Invalid simulation settings")
    if events is None:
        count = precipitation_event_count
        if count is None:
            count = 4 if scenario == "intermittent_snowfall" else int(kind != "none")
        limit = duration / 2 if scenario in ("rain_then_freeze", "snow_then_warming") else duration
        length = precipitation_event_duration
        if length is None:
            length = (
                limit
                if scenario == "prolonged_snowfall" and count == 1
                else min(6, limit / max(1, count) / 2)
            )
        rate = intensity if precipitation_intensity is None else precipitation_intensity
        if type(count) is not int or count < 0 or length <= 0 or count * length > limit or rate < 0:
            raise ValueError("Invalid precipitation schedule")
        events = (
            tuple(
                PrecipitationEvent((i + 1) * limit / count - length, length, rate, kind)
                for i in range(count)
            )
            if rate
            else ()
        )
    events = sorted(events, key=lambda e: e.start_hour)
    bounds = [0.0, duration]
    last = 0
    for event in events:
        if (
            event.start_hour < last - 1e-10
            or event.start_hour + event.duration_hours > duration + 1e-10
        ):
            raise ValueError("Events overlap or exceed the history")
        last = event.start_hour + event.duration_hours
        bounds.extend([event.start_hour, last])
    if temperature_knots is not None:
        knots, levels = np.asarray(temperature_knots, dtype=float).T
        if (
            knots[0] != 0
            or knots[-1] != duration
            or not np.isfinite([knots, levels]).all()
            or np.any(np.diff(knots) <= 0)
        ):
            raise ValueError("Temperature knots must span the simulation in order")
        bounds.extend(knots)
        pattern = "piecewise"
    elif pattern in ("rapid_drop", "cold_front", "rapid_increase"):
        bounds.extend([duration / 2, min(duration, duration / 2 + transition_hours)])
    start = utc(start_time)
    # Build a UTC grid; daylight follows the local clock even over DST transitions.
    # Quantize once to microseconds so recurring fractions of an hour land on exact minutes.
    grid = np.r_[np.arange(0, duration, sampling_interval_minutes / 60), bounds]
    ticks = np.unique(np.rint(grid * 3_600_000_000).astype(np.int64))
    stamps = start + pd.to_timedelta(ticks, unit="us")
    t = ticks / 3_600_000_000
    mid = (t[1:] + t[:-1]) / 2

    def clock(hours):
        local = (
            start + pd.to_timedelta(np.rint(hours * 3_600_000_000).astype(np.int64), unit="us")
        ).tz_convert(local_timezone)
        return np.asarray(local.hour + local.minute / 60 + local.second / 3600)

    rng = np.random.default_rng(random_seed)
    anchors = np.arange(0, duration + correlation_hours, correlation_hours)

    def variation(times):
        return np.interp(times, anchors, rng.random(len(anchors)))

    if pattern == "piecewise":
        temp = np.interp(t, knots, levels)
    elif pattern == "constant":
        temp = np.full(t.size, baseline, dtype=float)
    elif pattern in ("daily", "repeated"):
        period = 24 if pattern == "daily" else 12
        temp = baseline + daily_temperature_amplitude_c * np.cos(
            2 * np.pi * (clock(t) - 14) / period
        )
    elif pattern in ("warming", "cooling"):
        temp = baseline + (1 if pattern == "warming" else -1) * temperature_change_c * t / duration
    elif pattern in ("rapid_drop", "cold_front", "rapid_increase"):
        change = temperature_change_c * (1 if pattern == "rapid_increase" else -1)
        temp = baseline + change * np.clip((t - duration / 2) / transition_hours, 0, 1)
    else:
        raise ValueError("Unknown temperature pattern")
    temp += temperature_noise_scale * np.interp(t, anchors, rng.standard_normal(len(anchors)))
    types = np.full(mid.size, "none", dtype="U16")
    lwe, snow, rain, ice = np.zeros((4, mid.size))
    for event in events:
        active = (mid >= event.start_hour) & (mid < event.start_hour + event.duration_hours)
        types[active] = event.kind
        rate = event.intensity_mm_h
        lwe[active] = rate
        sf, ff = event.snow_fraction, event.freezing_rain_fraction
        snow[active] = rate * sf * snow_to_liquid_ratio / 10
        rain[active] = rate * (1 - sf - ff)
        ice[active] = rate * ff
    wet = lwe > 0

    def varied(limits):
        return limits[0] + (limits[1] - limits[0]) * variation(mid)

    wind = varied(wind_speed_range)
    gust = wind + gust_increment_mps * variation(mid)
    humidity = np.clip(varied(humidity_range) + wet * wet_humidity_boost_pct, *humidity_range)
    clouds = np.clip(varied(cloud_range) + wet * wet_cloud_boost_pct, 0, 100)
    light = np.clip((clock(mid) - sunrise) / (sunset - sunrise), 0, 1)
    solar = np.where(
        (light > 0) & (light < 1),
        peak_solar_w_m2 * np.sin(np.pi * light) * (1 - cloud_attenuation * clouds / 100),
        0,
    )
    visibility = visibility_m * variation(mid) * np.where(wet, wet_visibility_factor, 1.0)
    data = dict(
        zip(
            VARIABLES,
            [
                temp,
                *[
                    np.r_[np.nan, v]
                    for v in (humidity, wind, gust, lwe, snow, rain, ice, solar, clouds, visibility)
                ],
            ],
            strict=True,
        )
    )
    missing = rng.random(t.size) < missing_data_rate
    for values in data.values():
        values[missing] = np.nan
    categories = np.concatenate((["unknown"], types))
    categories[missing] = "unknown"
    metadata = dict(
        scenario=scenario,
        source="synthetic",
        duration_hours=duration,
        sampling_interval_minutes=sampling_interval_minutes,
        random_seed=random_seed,
        local_timezone=local_timezone,
        baseline_temperature_c=baseline,
        temperature_pattern=pattern,
        temperature_noise_scale=temperature_noise_scale,
        missing_data_rate=missing_data_rate,
        events=[asdict(e) for e in events],
        temperature_knots=temperature_knots,
        daily_temperature_amplitude_c=daily_temperature_amplitude_c,
        wind_speed_range=wind_speed_range,
        humidity_range=humidity_range,
        daylight_hours=daylight_hours,
        correlation_hours=correlation_hours,
        transition_hours=transition_hours,
        temperature_change_c=temperature_change_c,
    )
    return WeatherProfile(
        stamps,
        **data,
        precipitation_type=categories,
        snow_to_liquid_ratio=snow_to_liquid_ratio,
        metadata=metadata,
    )


def controlled_experiments(sampling_interval_minutes=60):
    def build(temp=-5, events=(), knots=None):
        return generate_weather(
            baseline_temperature_c=temp,
            temperature_pattern="constant",
            temperature_noise_scale=0,
            temperature_knots=knots,
            events=events,
            sampling_interval_minutes=sampling_interval_minutes,
        )

    recent = build(events=(PrecipitationEvent(42, 6, 2, "snow"),))
    end = recent.timestamp[-1]
    profiles = {
        "A": build(),
        "B": recent,
        "C": build(events=(PrecipitationEvent(6, 6, 2, "snow"),)),
        "D": build(
            3, (PrecipitationEvent(18, 6, 2, "rain"),), ((0, 3), (24, 3), (28, -5), (48, -5))
        ),
        "E": build(knots=((0, -5), (12, 5), (24, -5), (36, 5), (48, -5))),
        "F": build(-2, (PrecipitationEvent(44, 4, 1, "freezing_rain"),)),
        "G1": recent,
        "G2": recent,
        "H": recent,
    }
    gap = (recent.timestamp > end - pd.Timedelta(hours=18)) & (
        recent.timestamp <= end - pd.Timedelta(hours=12)
    )
    profiles["I"] = replace(
        recent,
        **{k: np.where(gap, np.nan, getattr(recent, k)) for k in RATES},
        precipitation_type=np.where(gap, "unknown", recent.precipitation_type),
    )
    profiles = {
        key: replace(p, metadata={**p.metadata, "scenario": key}) for key, p in profiles.items()
    }
    records = {
        key: MaintenanceObservation(
            is_plowed=True if elapsed else None,
            hours_since_plowing=elapsed,
            observation_time=end,
            observation_source="synthetic",
        )
        for key, elapsed in [("G1", 1), ("G2", 12), ("H", None)]
    }
    return profiles, records
