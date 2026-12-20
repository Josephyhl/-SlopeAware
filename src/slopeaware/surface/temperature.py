from dataclasses import replace
from math import isfinite

from .state import LATENT_HEAT_J_KG, SurfaceState


def advance_temperature(
    state: SurfaceState,
    seconds: float,
    air_c: float,
    solar_w_m2: float = 0,
    wind_mps: float = 0,
    prescribed_c: float | None = None,
):
    """Return updated state, external energy and latent heat released (J/m²)."""
    if not isfinite(seconds) or seconds <= 0 or solar_w_m2 < 0 or wind_mps < 0:
        raise ValueError("Invalid forcing or timestep")
    p = state.parameters
    capacity = p.heat_capacity_j_m2_k
    old = state.surface_temperature_c
    if prescribed_c is not None:
        return (
            replace(state, surface_temperature_c=prescribed_c),
            capacity * (prescribed_c - old),
            0.0,
        )
    h = p.air_exchange + p.wind_exchange_w_s_m3_k * wind_mps
    flux = p.solar_absorptivity * solar_w_m2 + p.extra_flux_w_m2
    point = p.freezing_point_c
    # Implicit sensible heat exchange at the phase boundary gives the energy budget.
    budget = capacity * (old - point) + seconds * (h * (air_c - point) + flux)
    fresh, packed, ice, water = (
        state.fresh_snow_swe_mm,
        state.packed_snow_swe_mm,
        state.ice_swe_mm,
        state.liquid_water_mm,
    )
    if budget < 0:
        frozen = min(water, -budget / LATENT_HEAT_J_KG)
        water -= frozen
        ice += frozen
        latent = frozen * LATENT_HEAT_J_KG
    else:
        melt = budget / LATENT_HEAT_J_KG
        a = min(fresh, melt)
        b = min(packed, melt - a)
        c = min(ice, melt - a - b)
        fresh -= a
        packed -= b
        ice -= c
        water += a + b + c
        latent = -(a + b + c) * LATENT_HEAT_J_KG
    temp = point + (budget + latent) / (capacity + h * seconds)
    external = seconds * (h * (air_c - temp) + flux)
    return (
        replace(
            state,
            surface_temperature_c=temp,
            fresh_snow_swe_mm=fresh,
            packed_snow_swe_mm=packed,
            ice_swe_mm=ice,
            liquid_water_mm=water,
        ),
        external,
        latent,
    )
