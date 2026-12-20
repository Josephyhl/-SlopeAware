from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Literal, get_args

Responsibility = Literal["state", "municipal", "private", "shared", "unknown"]
Frequency = Literal["frequent", "regular", "occasional", "on_request", "none", "unknown"]
Source = Literal["synthetic", "official", "user_reported", "inferred", "unknown"]


def validate_flags(*flags):
    if any(flag is not None and type(flag) is not bool for flag in flags):
        raise ValueError("Expected True, False or None")


@dataclass(frozen=True)
class MaintenancePolicy:
    winter_maintenance: bool | None = None
    maintenance_responsibility: Responsibility = "unknown"
    maintenance_frequency: Frequency = "unknown"

    def __post_init__(self):
        validate_flags(self.winter_maintenance)
        if self.maintenance_responsibility not in get_args(Responsibility):
            raise ValueError("Invalid maintenance responsibility")
        if self.maintenance_frequency not in get_args(Frequency):
            raise ValueError("Invalid maintenance frequency")


@dataclass(frozen=True)
class MaintenanceObservation:
    """Flags report each action during the 24 hours ending at the observation instant.

    True means performed, False confirmed absent, None unreported. Hours measure time
    since the last action as of that instant, even if outside the window. An omitted
    timestamp leaves the instant unspecified. No flag describes road clearance.
    """

    is_plowed: bool | None = None
    is_salted: bool | None = None
    is_sanded: bool | None = None
    hours_since_plowing: float | None = None
    hours_since_salting: float | None = None
    hours_since_sanding: float | None = None
    observation_time: datetime | None = None
    observation_source: Source = "unknown"

    def __post_init__(self):
        validate_flags(self.is_plowed, self.is_salted, self.is_sanded)
        if self.observation_source not in get_args(Source):
            raise ValueError("Invalid observation source")
        if self.observation_time is not None and (
            not isinstance(self.observation_time, datetime)
            or self.observation_time.utcoffset() is None
        ):
            raise ValueError("Observation time must be timezone-aware")
        for hours in (self.hours_since_plowing, self.hours_since_salting, self.hours_since_sanding):
            if hours is not None and (isinstance(hours, bool) or not isfinite(hours) or hours < 0):
                raise ValueError("Elapsed hours must be finite and nonnegative")
