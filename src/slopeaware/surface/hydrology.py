from dataclasses import replace
from math import expm1, isfinite

from .state import SurfaceState


def redistribute(state: SurfaceState, hours: float) -> SurfaceState:
    """Compact snow, then drain mobile water through competing first-order sinks."""
    if not isfinite(hours) or hours < 0:
        raise ValueError("Invalid elapsed time")
    p = state.parameters
    fresh = state.fresh_snow_swe_mm
    remaining = fresh * (1 - p.hourly_compaction_fraction) ** hours
    infiltration = p.infiltration_per_hour
    if state.surface_temperature_c <= p.freezing_point_c:
        infiltration *= p.frozen_infiltration_fraction
    rate = infiltration + p.drainage_per_hour
    mobile = max(state.liquid_water_mm - p.retention_mm, 0)
    lost = mobile * (-expm1(-rate * hours))
    runoff = lost * (p.drainage_per_hour / rate) if rate else 0
    salt = state.surface_salt_mass_g_m2
    washed = (
        salt * p.salt_washoff_fraction * (lost / state.liquid_water_mm)
        if state.liquid_water_mm
        else 0
    )
    return replace(
        state,
        fresh_snow_swe_mm=remaining,
        packed_snow_swe_mm=state.packed_snow_swe_mm + (fresh - remaining),
        liquid_water_mm=state.liquid_water_mm - lost,
        cumulative_runoff_mm=state.cumulative_runoff_mm + runoff,
        cumulative_infiltration_mm=state.cumulative_infiltration_mm + (lost - runoff),
        surface_salt_mass_g_m2=salt - washed,
        cumulative_salt_removed_g_m2=state.cumulative_salt_removed_g_m2 + washed,
    )
