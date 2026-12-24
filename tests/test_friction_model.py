from dataclasses import replace

import pytest

from slopeaware.friction.model import estimate_friction, friction_force, simulate_friction
from slopeaware.friction.parameters import DIRECTIONS, REGISTRY
from slopeaware.friction.tires import TIRES, TireConfiguration
from slopeaware.roads.attributes import RoadInterval, SurfaceProfile
from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.simulation.friction import example_states
from slopeaware.simulation.weather import START, PrecipitationEvent, generate_weather
from slopeaware.surface.state import SurfaceState

TIRE = TireConfiguration("all_season")


@pytest.mark.parametrize(
    "mu,expected", [(0.1, 400), (0.2, 800), (0.3, 1200), (0.4, 1600), (0.8, 3200)]
)
def test_force(mu, expected):
    assert friction_force(mu, 4000) == expected


def test_separate_modes_and_directions():
    for p in REGISTRY:
        state = example_states()[p.condition]
        tire = TireConfiguration(p.tire_type, p.device)
        evidence = estimate_friction(tire, p.material, state)
        assert all(getattr(evidence, d).central is None for d in DIRECTIONS)
        demo = estimate_friction(tire, p.material, state, mode="synthetic")
        assert getattr(demo, p.direction) == p.band
        assert demo.parameter_source == "synthetic" and demo.source_reference == p.source_reference
    result = estimate_friction(TIRE, "asphalt", example_states()["dry"], mode="synthetic")
    assert len({result.mu_lateral, result.mu_traction, result.mu_braking}) == 3
    assert result == estimate_friction(
        replace(TIRE, manufacturer="Test", three_peak_mountain_snowflake=True),
        "asphalt",
        example_states()["dry"],
        mode="synthetic",
    )


@pytest.mark.parametrize(
    "tire,material,state",
    [
        (TireConfiguration("unknown"), "asphalt", "dry"),
        (TIRE, "unknown", "wet"),
        (TireConfiguration("winter", "unknown"), "asphalt", "fresh_snow"),
        (TireConfiguration("all_season", "snow_chains"), "asphalt", "dry"),
        (TIRE, "sand", "wet"),
        (TIRE, "asphalt", "unknown"),
    ],
)
def test_unsupported(tire, material, state):
    s = example_states().get(state, SurfaceState.unknown(START))
    r = estimate_friction(tire, material, s, mode="synthetic")
    assert r.mu_traction is None and r.uncertainty_reason


def test_temperature_and_speed_domain():
    ice = example_states()["ice"]

    def traction(t):
        return estimate_friction(
            TIRE, "asphalt", replace(ice, surface_temperature_c=t), mode="synthetic"
        ).mu_traction

    assert traction(-12.5) == pytest.approx(0.12 * 0.95)
    assert traction(-5) > traction(-20) and traction(-5) > traction(0)
    assert traction(-21) is traction(1) is traction(None) is None
    p = replace(REGISTRY[0], speed_range_mps=(2, 4))

    def limited(speed):
        return estimate_friction(
            TireConfiguration(p.tire_type),
            p.material,
            example_states()[p.condition],
            mode="synthetic",
            registry=(p,),
            speed_mps=speed,
        )

    assert limited(3).traction == p.band
    assert limited(5).mu_traction is limited(None).mu_traction is None


def test_mixed_compartments():
    states = example_states()

    def estimate(s):
        return estimate_friction(TIRE, "asphalt", s, mode="synthetic")

    result = estimate(states["mixed"])
    assert result.mu_traction is None and "unknown contact" in result.uncertainty_reason
    assert result.traction.lower_bound == estimate(states["ice"]).traction.lower_bound
    assert result.traction.upper_bound == estimate(states["fresh_snow"]).traction.upper_bound
    assert estimate(replace(states["mixed"], ice_swe_mm=50)) == result
    assert (
        estimate(replace(states["ice"], liquid_water_mm=0.5)).traction.upper_bound
        == estimate(states["wet"]).traction.upper_bound
    )
    assert estimate(states["slush"]).mu_traction is not None


def test_comparisons():
    states = example_states()
    for kind in TIRES[:-1]:
        for name, state in states.items():
            if name != "mixed":
                assert (
                    estimate_friction(
                        TireConfiguration(kind), "asphalt", state, mode="synthetic"
                    ).mu_braking
                    is not None
                )
    for name in ("dry", "wet", "fresh_snow", "ice"):
        a, b = [
            estimate_friction(TIRE, m, states[name], mode="synthetic")
            for m in ("asphalt", "gravel")
        ]
        assert a.mu_traction != b.mu_traction
    for device in ("snow_chains", "snow_socks"):
        with_device = replace(TIRE, traction_device=device)
        ratios = []
        for name in ("fresh_snow", "packed_snow", "ice", "slush"):
            a, b = [
                estimate_friction(t, "asphalt", states[name], mode="synthetic")
                for t in (TIRE, with_device)
            ]
            ratios.extend(getattr(b, d).central / getattr(a, d).central for d in DIRECTIONS)
        assert len(set(ratios)) > 1


def test_historical_cutoff():
    w = generate_weather(duration_hours=4, events=(PrecipitationEvent(0, 2, 2, "snow"),))
    cutoff = w.timestamp[2]
    future = replace(
        w,
        air_temperature_c=[*w.air_temperature_c[:3], 20, 25],
        rainfall_rate_mm_h=[*w.rainfall_rate_mm_h[:3], 3, 3],
        precipitation_rate_mm_h=[*w.precipitation_rate_mm_h[:3], 3, 3],
        precipitation_type=[*w.precipitation_type[:3], "rain", "rain"],
    )

    def run(weather, record):
        road = SurfaceProfile(100, (RoadInterval(0, 100, "asphalt", observation=record),))
        return simulate_friction(
            "route", road, weather, cutoff, {0: SurfaceState.dry(START, -5)}, TIRE, mode="synthetic"
        )

    obs = MaintenanceObservation(True, hours_since_plowing=3, observation_time=w.timestamp[-1])
    assert run(w, MaintenanceObservation()) == run(future, obs)
    past = replace(obs, observation_time=cutoff, hours_since_plowing=1)
    assert run(w, past)[0].state.total_snow_depth_cm < run(w, obs)[0].state.total_snow_depth_cm
    assert "missing maintenance" in run(w, obs)[0].estimate.uncertainty_reason
