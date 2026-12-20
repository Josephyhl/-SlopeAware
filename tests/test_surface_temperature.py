from dataclasses import replace

import pytest

from slopeaware.simulation.weather import START
from slopeaware.surface.state import SurfaceParameters, SurfaceState
from slopeaware.surface.temperature import advance_temperature


@pytest.mark.parametrize("air", [-15, 15])
def test_relaxation(air):
    state = SurfaceState.dry(START, 0)
    for _ in range(5):
        old = state.surface_temperature_c
        state, energy, latent = advance_temperature(state, 3600, air)
        assert state.surface_temperature_c == pytest.approx((old + air / 2) / 1.5)
        assert abs(state.surface_temperature_c - air) < abs(old - air)
        assert energy == pytest.approx(120000 * (state.surface_temperature_c - old))
        assert latent == 0


def test_solar_and_exchange_override():
    p = SurfaceParameters(air_exchange_w_m2_k=0, solar_absorptivity=0.5, wind_exchange_w_s_m3_k=2)
    s = SurfaceState.dry(START, 0, p)
    warmed, energy, _ = advance_temperature(s, 600, -10, 200)
    assert energy == 60000
    assert warmed.surface_temperature_c == 0.5
    cooled, _, _ = advance_temperature(s, 600, -10, 0, 4)
    assert cooled.surface_temperature_c < 0


@pytest.mark.parametrize("flux,water,ice,latent", [(334, 1, 4, -334000), (-668, 3, 2, 668000)])
def test_latent_energy(flux, water, ice, latent):
    p = SurfaceParameters(air_exchange_w_m2_k=0, extra_flux_w_m2=flux)
    s = SurfaceState(START, 0, 0, 0, 5 if flux < 0 else 0, 5 if flux > 0 else 0, parameters=p)
    result, external, released = advance_temperature(s, 1000, 0)
    assert result.liquid_water_mm == water and result.ice_swe_mm == ice
    assert released == latent == -external
    assert result.surface_temperature_c == 0 and result.accounted_water_mm == 5


def test_melt_order_and_excess_heat():
    p = SurfaceParameters(air_exchange_w_m2_k=0, extra_flux_w_m2=334)
    s = SurfaceState(START, 0, 1, 1, 0, 1, parameters=p)
    melted, _, latent = advance_temperature(s, 1500, 0)
    assert (melted.fresh_snow_swe_mm, melted.packed_snow_swe_mm, melted.ice_swe_mm) == (0, 0.5, 1)
    assert latent == -501000
    final, _, _ = advance_temperature(melted, 2500, 0)
    assert final.liquid_water_mm == 3
    assert final.surface_temperature_c == pytest.approx(334000 / p.heat_capacity_j_m2_k)
    assert final.accounted_water_mm == s.accounted_water_mm


def test_freezing_point_and_mass_limit():
    p = SurfaceParameters(freezing_point_c=-2, air_exchange_w_m2_k=0, extra_flux_w_m2=-334)
    s = replace(SurfaceState.dry(START, -2, p), liquid_water_mm=0.1)
    after, _, latent = advance_temperature(s, 1000, 0)
    assert after.ice_swe_mm == 0.1 and latent == 33400
    assert after.surface_temperature_c < -2
