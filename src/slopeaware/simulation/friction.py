"""Deterministic inputs for the Phase 6A experiments."""

from dataclasses import replace

from slopeaware.friction.model import FrictionEstimate, FrictionInterval, friction_profile
from slopeaware.friction.parameters import Band
from slopeaware.friction.tires import TIRES, TireConfiguration
from slopeaware.roads.attributes import RoadInterval, SurfaceProfile
from slopeaware.surface.state import SurfaceState

from .geometry import generate_geometry
from .roads import generate_road
from .surface_state import spatial_experiment
from .weather import START


def example_states():
    dry = SurfaceState.dry(START, -5)
    return {
        "dry": dry,
        "wet": replace(dry, liquid_water_mm=1),
        "fresh_snow": replace(dry, fresh_snow_swe_mm=4),
        "packed_snow": replace(dry, packed_snow_swe_mm=9),
        "ice": replace(dry, ice_swe_mm=1),
        "slush": replace(dry, fresh_snow_swe_mm=2, liquid_water_mm=1),
        "mixed": replace(dry, fresh_snow_swe_mm=2, ice_swe_mm=1),
    }


def analytical_route(key):
    """E uses longitudinal inputs. F deliberately repeats one input on all three axes."""
    if key not in ("E", "E_gap", "F1", "F2", "F1_down", "F2_down"):
        raise ValueError("Unknown spatial experiment")
    e = key.startswith("E")
    if e:
        limits = [0, 700, 900, 1000]
        values = [0.6, 0.3, 0.1 if key == "E" else None]
        conditions = ["dry", "fresh_snow", "ice"]
    else:
        start = 490 if key.startswith("F1") else 100
        limits = [0, start, start + 20, 1000]
        values = [0.6, 0.1, 0.6]
        conditions = ["dry", "ice", "dry"]
    states = example_states()
    intervals = []
    for a, b, mu, condition in zip(limits[:-1], limits[1:], values, conditions, strict=True):
        band = Band(mu, mu, mu)
        estimate = FrictionEstimate(
            band,
            band,
            Band() if e else band,
            "synthetic",
            "synthetic",
            "fixed analytical input" if mu is not None else "withheld coefficient",
            "fixture:" + key,
        )
        intervals.append(
            FrictionInterval(
                key, a, b, TireConfiguration("unknown"), "asphalt", states[condition], estimate
            )
        )
    road = SurfaceProfile(1000, (RoadInterval(0, 1000, "asphalt"),), (500,))
    grade = -12 if key.endswith("down") else 12
    elevation = generate_road("custom", segments=[(400, 0), (200, grade), (400, 0)])
    geometry = generate_geometry("sharp_curve", road_length_m=1000)
    return intervals, road, elevation, geometry


def spatial_cases():
    for key in ("E", "E_gap", "F1", "F2", "F1_down", "F2_down"):
        yield key, analytical_route(key)
    road, elevation, geometry, weather, histories = spatial_experiment()
    states = {a: history[-1].state for a, history in histories.items()}
    for tire in TIRES[1:-1]:
        key = "G_" + tire
        rows = friction_profile(
            "phase5b_J",
            road,
            states,
            TireConfiguration(tire),
            weather.timestamp[-1],
            mode="synthetic",
        )
        yield key, (rows, road, elevation, geometry)
