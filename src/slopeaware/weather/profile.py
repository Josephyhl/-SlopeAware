from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from numpy.typing import NDArray

PRECIP_TYPES = ("none", "rain", "snow", "freezing_rain", "mixed", "unknown")
RATES = (
    "precipitation_rate_mm_h",
    "snowfall_rate_cm_h",
    "rainfall_rate_mm_h",
    "freezing_rain_rate_mm_h",
)
VARIABLES = (
    "air_temperature_c",
    "relative_humidity_pct",
    "wind_speed_mps",
    "wind_gust_mps",
    *RATES,
    "solar_radiation_w_m2",
    "cloud_cover_pct",
    "visibility_m",
)
type Values = NDArray[np.float64]


def utc(value: datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Expected a timezone-aware timestamp")
    return stamp.tz_convert("UTC")


@dataclass(frozen=True, eq=False)
class WeatherProfile:
    """Temperature is instantaneous. Other fields describe (previous time, timestamp].

    Rates, humidity, wind, radiation, cloud and visibility are interval averages,
    gust is the interval peak. The first row has no preceding duration.
    Temperature interpolation stops at missing samples or gaps longer than six
    hours by default. Set max_temperature_gap_hours to None to allow any spacing.
    Missing numeric observations are NaN, missing categories are 'unknown'.
    """

    timestamp: pd.DatetimeIndex
    air_temperature_c: Values
    relative_humidity_pct: Values | None = None
    wind_speed_mps: Values | None = None
    wind_gust_mps: Values | None = None
    precipitation_rate_mm_h: Values | None = None
    snowfall_rate_cm_h: Values | None = None
    rainfall_rate_mm_h: Values | None = None
    freezing_rain_rate_mm_h: Values | None = None
    solar_radiation_w_m2: Values | None = None
    cloud_cover_pct: Values | None = None
    visibility_m: Values | None = None
    precipitation_type: NDArray[np.str_] | None = None
    snow_to_liquid_ratio: float = 10
    metadata: dict = field(default_factory=dict)
    max_temperature_gap_hours: float | None = 6

    def __post_init__(self):
        limit = self.max_temperature_gap_hours
        if limit is not None and (not np.isfinite(limit) or limit <= 0):
            raise ValueError("Maximum temperature gap must be positive")
        stamps = pd.DatetimeIndex([utc(t) for t in self.timestamp])
        n = len(stamps)
        if n < 2 or stamps.has_duplicates or not stamps.is_monotonic_increasing:
            raise ValueError("Need two or more strictly increasing timestamps")
        object.__setattr__(self, "timestamp", stamps)
        for name in VARIABLES:
            data = getattr(self, name)
            a = np.full(n, np.nan) if data is None else np.array(data, dtype=float, copy=True)
            if a.shape != (n,) or np.isinf(a).any():
                raise ValueError(f"Invalid length or infinite value in {name}")
            if name != "air_temperature_c" and (a < 0).any():
                raise ValueError(f"Negative {name}")
            if name.endswith("_pct") and (a > 100).any():
                raise ValueError(f"Invalid percentage in {name}")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if (self.wind_gust_mps < self.wind_speed_mps).any():
            raise ValueError("Gust below sustained wind")
        types = self.precipitation_type
        if types is None:
            types = ["unknown"] * n
        types = np.array(["unknown" if pd.isna(v) else v for v in types], dtype=str)
        if types.shape != (n,) or not np.isin(types, PRECIP_TYPES).all():
            raise ValueError("Invalid precipitation types")
        types.setflags(write=False)
        object.__setattr__(self, "precipitation_type", types)
        ratio = self.snow_to_liquid_ratio
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("Snow-to-liquid ratio must be positive")
        components = np.array(
            [
                self.rainfall_rate_mm_h,
                self.snowfall_rate_cm_h * 10 / ratio,
                self.freezing_rain_rate_mm_h,
            ]
        )
        total = self.precipitation_rate_mm_h
        known = np.isfinite(components).all(axis=0)
        subtotal = np.nansum(components, axis=0)
        if np.any(
            np.isfinite(total)
            & (known | (subtotal > total))
            & ~np.isclose(total, subtotal, rtol=1e-10, atol=1e-12)
        ):
            raise ValueError("Inconsistent precipitation components")
        positive = components > 0
        for i, kind in enumerate(("rain", "snow", "freezing_rain")):
            if np.any(
                (types == kind)
                & ((components[i] == 0) | (positive.sum(axis=0) > positive[i].astype(int)))
            ):
                raise ValueError("Inconsistent precipitation type")
        if (
            np.any((types == "none") & ((subtotal > 0) | (total > 0)))
            or np.any((types == "mixed") & known & (positive.sum(axis=0) < 2))
            or np.any(~np.isin(types, ["none", "unknown"]) & (total == 0))
        ):
            raise ValueError("Inconsistent precipitation type")

    def local_time(self, timezone: str = "America/New_York") -> pd.DatetimeIndex:
        return self.timestamp.tz_convert(timezone)


class History:
    """Only observations available at analysis time. Coordinates are elapsed UTC hours."""

    def __init__(self, profile: WeatherProfile, analysis_time: datetime):
        self.profile = profile
        self.end = utc(analysis_time)
        self.origin = profile.timestamp[0]
        self.duration = (self.end - self.origin).total_seconds() / 3600
        if self.duration < 0:
            raise ValueError("Analysis precedes weather history")
        self.n = profile.timestamp.searchsorted(self.end, side="right")
        self.t = np.asarray((profile.timestamp[: self.n] - self.origin).total_seconds()) / 3600
        self.temp = profile.air_temperature_c[: self.n]
        self.dt = np.diff(self.t)
        # Break only the temperature interpolation grid. Rates describe complete intervals.
        self.temp_t = self.t
        limit = profile.max_temperature_gap_hours
        if limit is not None:
            gaps = np.flatnonzero(self.dt > limit)
            if gaps.size:
                self.temp_t = np.insert(self.t, gaps + 1, self.t[gaps] + self.dt[gaps] / 2)
                self.temp = np.insert(self.temp, gaps + 1, np.nan)

    def values(self, name):
        return getattr(self.profile, name)[1 : self.n]

    def current(self, name):
        if self.end != self.profile.timestamp[self.n - 1]:
            return "unknown" if name == "precipitation_type" else np.nan
        return getattr(self.profile, name)[self.n - 1]

    def integral(self, name, start=0.0, end=None):
        """Full amount and elapsed coverage. Never fill missing or unfinished intervals."""
        end = self.duration if end is None else end
        if start == end:
            return 0.0, 1.0
        weights = np.maximum(0, np.minimum(self.t[1:], end) - np.maximum(self.t[:-1], start))
        values = self.values(name)
        valid = np.isfinite(values)
        coverage = np.clip(weights[valid].sum() / (end - start), 0, 1)
        if start < 0 or end > self.t[-1] or np.any((weights > 0) & ~valid):
            return np.nan, coverage
        return weights[valid] @ values[valid], 1.0
