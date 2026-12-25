from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite, nan

import pandas as pd

from slopeaware.roads.attributes import SurfaceProfile
from slopeaware.roads.surface import SurfaceMaterial
from slopeaware.weather.profile import WeatherProfile, utc

from .hydrology import redistribute
from .maintenance import MaintenanceEvent, apply_event, observed_events
from .state import SurfaceParameters, SurfaceState
from .temperature import advance_temperature


@dataclass(frozen=True)
class Step:
    state: SurfaceState
    status: str = "known"
    precipitation_mm: float = nan
    cumulative_precipitation_mm: float = nan
    external_energy_j_m2: float = nan
    latent_heat_released_j_m2: float = nan
    water_mass_balance_error_mm: float = nan
    cumulative_water_mass_balance_error_mm: float = nan
    salt_balance_error_g_m2: float = nan
    energy_balance_error_j_m2: float = nan
    actions: tuple[str, ...] = ()


def simulate(
    weather: WeatherProfile,
    analysis_time: datetime,
    initial: SurfaceState | None = None,
    *,
    events: Iterable[MaintenanceEvent] = (),
    warmup_hours: float = 0,
    prescribed_temperature: Callable[[datetime], float] | None = None,
) -> list[Step]:
    """Reconstruct completed weather intervals as of analysis. A gap invalidates later states.

    Prescribed temperatures are an external thermostat for phase-disabled experiments.
    Warm-up runs from the first timestamp and suppresses output before its end.
    """
    cutoff = utc(analysis_time)
    times = weather.timestamp
    start = times[0]
    initial = initial if initial is not None else SurfaceState.unknown(start)
    if (
        initial.timestamp != start
        or cutoff < start
        or not isfinite(warmup_hours)
        or warmup_hours < 0
    ):
        raise ValueError("Invalid initial timestamp, analysis time or warm-up")
    report = start + pd.Timedelta(hours=warmup_hours)
    if report > cutoff:
        raise ValueError("Warm-up exceeds history")
    p = initial.parameters
    dt = pd.Timedelta(minutes=p.timestep_minutes)
    if dt <= pd.Timedelta(0):
        raise ValueError("Timestep below clock resolution")
    schedule = {}
    for event in sorted(set(events)):
        if start <= event.timestamp <= cutoff:
            schedule.setdefault(event.timestamp, []).append(event)
    boundaries = sorted(set(schedule) | {report, cutoff})
    state = initial
    rows = []
    precip = 0.0
    status = "known"
    if None in (
        state.accounted_water_mm,
        state.surface_temperature_c,
        state.surface_salt_mass_g_m2,
    ):
        status = "unknown_initial"

    def record(previous, added, energy, latent):
        nonlocal state, precip
        actions = schedule.get(state.timestamp, [])
        names = tuple(e.action for e in actions)
        if status != "known":
            rows.append(Step(state, status, actions=names))
            return
        for event in actions:
            state = apply_event(state, event)
        precip += added
        water = state.accounted_water_mm
        residual = previous.accounted_water_mm + added - water
        cumulative = initial.accounted_water_mm + precip - water
        salt = (
            initial.surface_salt_mass_g_m2
            + state.cumulative_salt_applied_g_m2
            - initial.cumulative_salt_applied_g_m2
            - state.surface_salt_mass_g_m2
            - (state.cumulative_salt_removed_g_m2 - initial.cumulative_salt_removed_g_m2)
        )
        heat = (
            energy
            + latent
            - p.heat_capacity_j_m2_k
            * (state.surface_temperature_c - previous.surface_temperature_c)
        )
        if (
            max(abs(residual), abs(cumulative)) > 1e-9 * max(1.0, water + precip)
            or abs(salt) > 1e-8
        ):
            raise ArithmeticError("Surface mass balance failed")
        if abs(heat) > 1e-6 + 1e-10 * (abs(energy) + abs(latent)):
            raise ArithmeticError("Surface energy balance failed")
        rows.append(
            Step(
                state,
                status,
                added,
                precip,
                energy,
                latent,
                residual,
                cumulative,
                salt,
                heat,
                names,
            )
        )

    record(initial, 0.0, 0.0, 0.0)
    for i in range(1, times.searchsorted(cutoff, side="right")):
        a, b = times[i - 1], times[i]
        span = (b - a).total_seconds() / 3600
        snow = weather.snowfall_rate_cm_h[i] * 10 / weather.snow_to_liquid_ratio
        rain = weather.rainfall_rate_mm_h[i] + weather.freezing_rain_rate_mm_h[i]
        left, right = weather.air_temperature_c[i - 1 : i + 1]
        solar = weather.solar_radiation_w_m2[i] if p.solar_absorptivity else 0.0
        wind = weather.wind_speed_mps[i] if p.wind_exchange_w_s_m3_k else 0.0
        required = [snow, rain]
        if prescribed_temperature is None:
            required.extend((solar, wind))
            if p.air_exchange or p.wind_exchange_w_s_m3_k:
                required.extend((left, right))
                if (
                    weather.max_temperature_gap_hours is not None
                    and span > weather.max_temperature_gap_hours
                ):
                    required.append(nan)
            else:
                left = right = 0.0
        if status == "known" and not all(map(isfinite, required)):
            status = "missing_weather"
        for stop in [t for t in boundaries if a < t < b] + [b]:
            while state.timestamp < stop:
                previous = state
                end = min(stop, state.timestamp + dt)
                if status != "known":
                    state = SurfaceState.unknown(end, p)
                    record(previous, nan, nan, nan)
                    continue
                seconds = (end - state.timestamp).total_seconds()
                hours = seconds / 3600
                air = (
                    left
                    + (right - left)
                    * ((state.timestamp - a).total_seconds() + seconds / 2)
                    / (b - a).total_seconds()
                )
                state = replace(
                    state,
                    timestamp=end,
                    fresh_snow_swe_mm=state.fresh_snow_swe_mm + snow * hours,
                    liquid_water_mm=state.liquid_water_mm + rain * hours,
                )
                target = prescribed_temperature(end) if prescribed_temperature else None
                state, energy, latent = advance_temperature(
                    state, seconds, air, solar, wind, target
                )
                state = redistribute(state, hours)
                record(previous, (snow + rain) * hours, energy, latent)
    if state.timestamp < cutoff:
        rows.append(Step(SurfaceState.unknown(cutoff, p), "incomplete_weather_interval"))
    return [row for row in rows if row.state.timestamp >= report]


def simulate_route(
    surface: SurfaceProfile,
    weather: WeatherProfile,
    analysis_time: datetime,
    initial_states: Mapping[float, SurfaceState],
    *,
    materials: Mapping[SurfaceMaterial, SurfaceParameters] | None = None,
    events: Mapping[float, Iterable[MaintenanceEvent]] | None = None,
    warmup_hours: float = 0,
    local_weather: Mapping[float, WeatherProfile] | None = None,
) -> dict[float, list[Step]]:
    """Key histories by interval start. Missing initial data remains unknown.

    A material override is an explicit scenario. Unknown material requires an override.
    Local weather replaces the route forcing for a section, such as sheltered precipitation.
    """
    histories = {}
    for section in surface.intervals:
        key = section.start_distance_m
        state = initial_states.get(key)
        override = (materials or {}).get(section.surface_material)
        if override and state:
            state = replace(state, parameters=override)
        elif section.surface_material == SurfaceMaterial.UNKNOWN and not override:
            state = None
        actions = observed_events(weather, analysis_time, (*section.history, section.observation))
        actions.extend((events or {}).get(key, ()))
        histories[key] = simulate(
            (local_weather or {}).get(key, weather),
            analysis_time,
            state,
            events=actions,
            warmup_hours=warmup_hours,
        )
    return histories
