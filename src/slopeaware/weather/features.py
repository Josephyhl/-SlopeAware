"""Time-weighted observed statistics. Full accumulations and changes require full coverage."""

from datetime import datetime, timedelta

import numpy as np

from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.terrain.features import longest_run

from .events import event_statistics, transitions
from .profile import RATES, History, WeatherProfile, utc


def _thermal(h, start=0.0):
    """Integrate temperature and its square exactly on linear pieces, splitting at zero."""
    left = max(0.0, start)
    t = np.r_[left, h.temp_t[h.temp_t > left]]
    z = np.interp(t, h.temp_t, h.temp)
    a, b = z[:-1], z[1:]
    valid = np.isfinite(a) & np.isfinite(b)
    dt = np.diff(t)[valid]
    a, b = a[valid], b[valid]
    span = h.duration - start
    known = dt.sum()
    complete = start >= 0 and h.temp_t[-1] == h.duration and valid.all()
    result = {"temperature_coverage_ratio": np.clip(known / span, 0, 1) if span else 1.0}
    mean = (dt @ ((a + b) / 2)) / known if known else np.nan
    x, y = a - mean, b - mean
    result["avg_temperature_c"] = mean
    result["temperature_std_c"] = (
        np.sqrt(dt @ ((x * x + x * y + y * y) / 3) / known) if known else np.nan
    )
    low, high = np.minimum(a, b), np.maximum(a, b)
    for sign, name, label in [(-1, "freezing", "below"), (1, "thawing", "above")]:
        lo, hi = (low, high) if sign == 1 else (-high, -low)
        fraction = np.divide(hi, hi - lo, out=(hi > 0).astype(float), where=(lo < 0) & (hi > 0))
        duration = dt * fraction
        result[f"hours_{label}_freezing"] = duration.sum() if complete else np.nan
        result[name + "_degree_hours"] = (
            duration @ ((np.maximum(lo, 0) + hi) / 2) if complete else np.nan
        )
    result["hours_at_freezing"] = dt[(a == 0) & (b == 0)].sum() if complete else np.nan
    return result


def _temperatures(h):
    result = _thermal(h)
    current = h.current("air_temperature_c")
    observed = h.temp[np.isfinite(h.temp)]
    result.update(
        current_temperature_c=current,
        min_temperature_c=observed.min() if observed.size else np.nan,
        max_temperature_c=observed.max() if observed.size else np.nan,
        temperature_range_c=np.ptp(observed) if observed.size else np.nan,
    )
    for hours in (1, 3, 6, 12, 24):
        start = h.duration - hours
        prior = np.interp(start, h.temp_t, h.temp, left=np.nan, right=np.nan)
        result[f"temperature_change_{hours}h_c"] = current - prior
    # A linear-window extreme has at least one edge at an observed knot.
    changes = []
    for run in np.split(np.arange(len(h.temp)), np.flatnonzero(~np.isfinite(h.temp))):
        run = run[np.isfinite(h.temp[run])]
        if run.size and h.temp_t[run[-1]] - h.temp_t[run[0]] >= 3:
            t, z = h.temp_t[run], h.temp[run]
            starts = np.union1d(t[t <= t[-1] - 3], t[t >= t[0] + 3] - 3)
            changes.extend(np.interp(starts + 3, t, z) - np.interp(starts, t, z))
    result["max_temperature_rise_3h_c"] = max(0, max(changes)) if changes else np.nan
    result["max_temperature_drop_3h_c"] = max(0, -min(changes)) if changes else np.nan
    return result


def _precipitation(h):
    result = {"current_precipitation_type": h.current("precipitation_type")}
    for field, windows, unit in zip(
        RATES, [(), (1, 3, 6, 12, 24, 48), (6, 12, 24, 48), (6, 24, 48)], ["mm", "cm", "mm", "mm"]
    ):
        name = field.split("_rate")[0]
        result["current_" + field] = h.current(field)
        values = h.values(field)
        total, coverage = h.integral(field)
        key = "total_precipitation_lwe_mm" if name == "precipitation" else f"total_{name}_{unit}"
        result[key] = total
        result[name + "_coverage_ratio"] = coverage
        for hours in windows:
            key = f"{name}_last_{hours}h"
            result[key + "_" + unit], result[key + "_coverage_ratio"] = h.integral(
                field, h.duration - hours
            )
        wet = values > 0
        if name in ("snowfall", "rainfall"):
            result["max_" + field] = np.nanmax(values) if np.isfinite(values).any() else np.nan
        if name in ("precipitation", "snowfall"):
            result[name + "_duration_hours"] = h.dt[wet].sum() if np.isfinite(total) else np.nan
        if name == "snowfall":
            result["longest_continuous_snowfall_hours"] = (
                longest_run(h.t, wet) if coverage else np.nan
            )
        if name != "precipitation":
            last = np.flatnonzero(wet)
            elapsed = np.nan
            if last.size and h.t[-1] == h.duration and np.isfinite(values[last[-1] :]).all():
                elapsed = h.duration - h.t[last[-1] + 1]
            result["hours_since_last_" + name] = elapsed
    return result


def weather_features(
    profile: WeatherProfile,
    analysis_time: datetime,
    *,
    threshold_c: float = 0,
    hysteresis_c: float = 0,
    min_duration_hours: float = 0,
    lookback_hours: float = 6,
) -> dict:
    """Degree hours use 0 C. Event counts describe observed runs; look back from latest crossing.

    Current fields require an exact timestamp. Means and extrema describe known data.
    Totals, durations and trailing accumulations are NaN with incomplete coverage.
    """
    h = History(profile, analysis_time)
    result = _temperatures(h) | _precipitation(h)
    result.update(
        event_statistics(h, threshold_c, hysteresis_c, min_duration_hours, lookback_hours)
    )
    for field, label, stat in [
        ("relative_humidity_pct", "humidity", "avg"),
        ("wind_speed_mps", "wind", "max"),
        ("wind_gust_mps", "wind_gust", "max"),
        ("visibility_m", "visibility", "min"),
        ("cloud_cover_pct", "cloud_cover", "avg"),
        ("solar_radiation_w_m2", "solar_radiation", "sum"),
    ]:
        total, coverage = h.integral(field)
        result[label + "_coverage_ratio"] = coverage
        name = field.removeprefix("relative_")
        result["current_" + name] = h.current(field)
        values = h.values(field)
        valid = np.isfinite(values)
        if stat == "sum":
            result["cumulative_solar_energy_wh_m2"] = total
        elif not valid.any():
            result[stat + "_" + name] = np.nan
        elif stat == "avg":
            result["avg_" + name] = np.average(values[valid], weights=h.dt[valid])
        else:
            result[stat + "_" + name] = getattr(values[valid], stat)()
    return result


def maintenance_features(
    profile: WeatherProfile,
    analysis_time: datetime,
    observation: MaintenanceObservation | None = None,
    *,
    plowing_time: datetime | None = None,
    salting_time: datetime | None = None,
    sanding_time: datetime | None = None,
) -> dict:
    """Explicit timestamps take precedence. Unknown actions have NaN amounts and coverage.

    Reports after the cutoff are unavailable. Complete post-action totals require
    observations spanning the action through analysis, including partial intervals.
    """
    h = History(profile, analysis_time)
    if (
        observation is None
        or observation.observation_time is None
        or utc(observation.observation_time) > h.end
    ):
        observation = MaintenanceObservation()
    result = {}
    for action, when, flag in [
        ("plowing", plowing_time, "is_plowed"),
        ("salting", salting_time, "is_salted"),
        ("sanding", sanding_time, "is_sanded"),
    ]:
        result[flag] = getattr(observation, flag)
        elapsed = getattr(observation, "hours_since_" + action)
        if when is None and elapsed is not None:
            when = utc(observation.observation_time) - timedelta(hours=elapsed)
        start = None
        if when is not None:
            when = utc(when)
            if when > h.end:
                raise ValueError("Maintenance action after analysis")
            start = (when - h.origin).total_seconds() / 3600
        result[action + "_time"] = when
        for field, unit in zip(RATES[1:], ("cm", "mm", "mm")):
            name = field.split("_rate")[0]
            if action == "sanding" and name != "snowfall":
                continue
            key = f"{name}_since_{action}"
            result[key + "_" + unit], result[key + "_coverage_ratio"] = (
                h.integral(field, start) if start is not None else (np.nan, np.nan)
            )
        if action == "plowing":
            stats = _thermal(h, start) if start is not None else {}
            for key in (
                "freezing_degree_hours",
                "thawing_degree_hours",
                "temperature_coverage_ratio",
            ):
                result[key + "_since_plowing"] = stats.get(key, np.nan)
            result["freeze_thaw_cycles_since_plowing"] = (
                transitions(h, start)[1]
                if np.isfinite(stats.get("freezing_degree_hours", np.nan))
                else np.nan
            )
    return result
