from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal

from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.weather.features import maintenance_features
from slopeaware.weather.profile import WeatherProfile, utc

from .state import SurfaceState


@dataclass(frozen=True, order=True)
class MaintenanceEvent:
    timestamp: datetime
    action: Literal["plowing", "salting", "sanding"]

    def __post_init__(self):
        object.__setattr__(self, "timestamp", utc(self.timestamp))
        if self.action not in ("plowing", "salting", "sanding"):
            raise ValueError("Invalid maintenance action")


def observed_events(
    weather: WeatherProfile, analysis_time: datetime, records: tuple[MaintenanceObservation, ...]
):
    """Resolve reported action times only, deduplicating repeated reports."""
    events = set()
    for record in records:
        times = maintenance_features(weather, analysis_time, record)
        for action in ("plowing", "salting", "sanding"):
            when = times[action + "_time"]
            if when is not None and when >= weather.timestamp[0]:
                events.add(MaintenanceEvent(when, action))
    return sorted(events)


def apply_event(state: SurfaceState, event: MaintenanceEvent) -> SurfaceState:
    if state.timestamp != event.timestamp:
        raise ValueError("Event timestamp does not match state")
    p = state.parameters
    if event.action == "plowing":
        fresh = state.fresh_snow_swe_mm * p.fresh_plow_fraction
        packed = state.packed_snow_swe_mm * p.packed_plow_fraction
        return replace(
            state,
            fresh_snow_swe_mm=state.fresh_snow_swe_mm - fresh,
            packed_snow_swe_mm=state.packed_snow_swe_mm - packed,
            cumulative_plowed_swe_mm=state.cumulative_plowed_swe_mm + fresh + packed,
        )
    if event.action == "salting":
        return replace(
            state,
            surface_salt_mass_g_m2=state.surface_salt_mass_g_m2 + p.salt_dose_g_m2,
            cumulative_salt_applied_g_m2=state.cumulative_salt_applied_g_m2 + p.salt_dose_g_m2,
        )
    return state
