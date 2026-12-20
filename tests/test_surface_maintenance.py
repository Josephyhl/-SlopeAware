from dataclasses import replace

import pandas as pd
import pytest

from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.simulation.weather import START, PrecipitationEvent, generate_weather
from slopeaware.surface.maintenance import MaintenanceEvent, apply_event, observed_events
from slopeaware.surface.simulation import simulate
from slopeaware.surface.state import SurfaceParameters, SurfaceState


def test_plow_partitions():
    state = SurfaceState(START, -1, 10, 10, 1, 1)
    result = apply_event(state, MaintenanceEvent(START, "plowing"))
    assert (result.fresh_snow_swe_mm, result.packed_snow_swe_mm) == (2, 8)
    assert result.liquid_water_mm == result.ice_swe_mm == 1
    assert result.cumulative_plowed_swe_mm == 10
    assert result.accounted_water_mm == state.accounted_water_mm


def test_fractional_times_and_duplicates():
    w = generate_weather(duration_hours=1, events=(PrecipitationEvent(0, 1, 2, "snow"),))
    p = SurfaceParameters(timestep_minutes=60, hourly_compaction_fraction=0, solar_absorptivity=0)
    start, end = w.timestamp
    first = start + pd.Timedelta(minutes=15)
    second = start + pd.Timedelta(minutes=45)
    plow = MaintenanceEvent(first, "plowing")
    events = [plow, plow, MaintenanceEvent(second, "salting"), MaintenanceEvent(end, "sanding")]
    rows = simulate(w, end, SurfaceState.dry(start, -5, p), events=events)
    assert [r.state.timestamp for r in rows] == [start, first, second, end]
    assert rows[1].state.cumulative_plowed_swe_mm == pytest.approx(0.4)
    assert rows[-1].state.fresh_snow_swe_mm == pytest.approx(1.6)
    assert rows[-1].state.surface_salt_mass_g_m2 == 10
    assert rows[-1].salt_balance_error_g_m2 == 0
    plain = simulate(
        w, end, SurfaceState.dry(start, -5, p), events=[plow, MaintenanceEvent(second, "sanding")]
    )[-1]
    assert plain.state.surface_temperature_c == rows[-1].state.surface_temperature_c


def test_observations_as_of_cutoff():
    w = generate_weather(duration_hours=2)
    end = w.timestamp[-1]
    unknown = MaintenanceObservation(is_plowed=True, observation_time=end)
    timed = replace(unknown, hours_since_plowing=1.5)
    assert observed_events(w, end, (unknown,)) == []
    assert observed_events(w, w.timestamp[1], (timed,)) == []
    assert observed_events(w, end, (timed, timed)) == [
        MaintenanceEvent(end - pd.Timedelta(hours=1.5), "plowing")
    ]


@pytest.mark.parametrize("action", ["salting", "sanding"])
def test_action_has_no_energy_or_water_input(action):
    s = SurfaceState(START, -3, 1, 2, 3, 4)
    result = apply_event(s, MaintenanceEvent(START, action))
    expected = (
        replace(s, surface_salt_mass_g_m2=10, cumulative_salt_applied_g_m2=10)
        if action == "salting"
        else s
    )
    assert result == expected
