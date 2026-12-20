"""Temperature transitions describe air only. A cycle is cold -> warm -> cold."""

from datetime import datetime, timedelta

import numpy as np

from .profile import History, WeatherProfile


def temperature_runs(history, start=0.0, threshold=0.0, hysteresis=0.0):
    """Split linear intervals at band edges. None breaks continuity; zero is neutral."""
    if not np.isfinite([threshold, hysteresis]).all() or hysteresis < 0:
        raise ValueError("Invalid temperature band")
    runs = []
    temp = history.temp - threshold
    for a, b, x, y in zip(history.temp_t[:-1], history.temp_t[1:], temp[:-1], temp[1:]):
        if b <= start:
            continue
        left = max(start, a)
        edges = [left, b]
        if np.isfinite(x + y) and x != y:
            for level in sorted({-hysteresis, hysteresis}):
                if min(x, y) < level < max(x, y):
                    crossing = a + (b - a) * (level - x) / (y - x)
                    if crossing > left:
                        edges.append(crossing)
        edges.sort()
        for lo, hi in zip(edges, edges[1:]):
            mid = x + (y - x) * ((lo + hi) / 2 - a) / (b - a)
            state = None if np.isnan(mid) else int(mid > hysteresis) - int(mid < -hysteresis)
            if runs and runs[-1][2] == state:
                runs[-1] = (runs[-1][0], hi, state)
            else:
                runs.append((lo, hi, state))
    return runs


def transitions(history, start=0.0, threshold_c=0.0, hysteresis_c=0.0, min_duration_hours=0.0):
    """Confirm runs after minimum dwell; date the crossing at entry into the new band."""
    if not np.isfinite(min_duration_hours) or min_duration_hours < 0:
        raise ValueError("Invalid minimum duration")
    prior = None
    warmed = False
    cycles = 0
    crossings = []
    for a, b, state in temperature_runs(history, start, threshold_c, hysteresis_c):
        if state is None:
            prior = None
            warmed = False
        elif state and b - a >= min_duration_hours:
            if prior is not None and prior != state:
                crossings.append((a, "freezing" if state < 0 else "thawing"))
                if state < 0 and warmed:
                    cycles += 1
                warmed = state > 0
            prior = state
    return crossings, cycles


def detect_events(
    profile: WeatherProfile,
    analysis_time: datetime,
    *,
    threshold_c: float = 0,
    hysteresis_c: float = 0,
    min_duration_hours: float = 0,
):
    """Return UTC crossing times and directions for observed runs only."""
    h = History(profile, analysis_time)
    events, _ = transitions(h, 0, threshold_c, hysteresis_c, min_duration_hours)
    return [(h.origin + timedelta(hours=t), kind) for t, kind in events]


def event_statistics(h, threshold_c, hysteresis_c, min_duration_hours, lookback_hours):
    if not np.isfinite(lookback_hours) or lookback_hours <= 0:
        raise ValueError("Invalid transition lookback")
    crossings, cycles = transitions(h, 0, threshold_c, hysteresis_c, min_duration_hours)
    runs = temperature_runs(h, 0, threshold_c, hysteresis_c)
    observed = any(s is not None for _, _, s in runs)
    result = {"freeze_thaw_cycle_count": cycles if observed else np.nan}
    for kind, sign, rate, key in [
        ("freezing", -1, "rainfall_rate_mm_h", "rainfall_before_freezing_mm"),
        ("thawing", 1, "snowfall_rate_cm_h", "snowfall_before_warming_cm"),
    ]:
        times = [t for t, k in crossings if k == kind]
        result[kind + "_crossing_count"] = len(times) if observed else np.nan
        result["hours_since_last_" + kind + "_crossing"] = (
            h.duration - times[-1] if times else np.nan
        )
        result["longest_continuous_" + kind + "_hours"] = max(
            (b - a for a, b, s in runs if s == sign), default=0.0 if observed else np.nan
        )
        amount, coverage = (
            h.integral(rate, times[-1] - lookback_hours, times[-1]) if times else (np.nan, np.nan)
        )
        result[key] = amount
        result[key + "_coverage_ratio"] = coverage
    return result
