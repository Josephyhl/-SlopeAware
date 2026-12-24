"""Phase 6B synthetic controls and spatial scenarios."""

from dataclasses import replace

from slopeaware.friction.model import FrictionEstimate, FrictionInterval, friction_profile
from slopeaware.friction.parameters import Band
from slopeaware.roads.attributes import RoadInterval, SurfaceProfile
from slopeaware.simulation.geometry import geometry_experiments
from slopeaware.simulation.surface_state import spatial_experiment
from slopeaware.simulation.surfaces import controlled_roads
from slopeaware.simulation.weather import START
from slopeaware.surface.state import SurfaceState
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.dynamics import hill_start
from slopeaware.vehicle.features import route_dynamics
from slopeaware.vehicle.forces import kmh_to_mps
from slopeaware.vehicle.parameters import synthetic_vehicle

BASE = synthetic_vehicle("sedan", "fwd", "all_season")
VEHICLES = {
    "fwd_sedan": BASE,
    "awd_crossover": synthetic_vehicle("crossover", "awd", "all_season"),
    "awd_crossover_winter": synthetic_vehicle("crossover", "awd", "winter"),
    "awd_suv_winter": synthetic_vehicle("suv", "awd", "winter"),
    "rwd_sedan": replace(BASE, drivetrain="rwd"),
}
CONTROLS = {
    "mass_only": replace(BASE, vehicle_mass_kg=2100),
    "clearance_only": replace(BASE, ground_clearance_mm=220),
    "drive_only": replace(BASE, drivetrain="awd"),
    "tire_only": replace(BASE, tire=VEHICLES["awd_suv_winter"].tire),
}
SPEEDS = (5, 10, 20, 30, 40)
UTILIZATIONS = (0.4, 0.5, 0.7, 0.8, 1.0)
ELLIPSE_POINTS = ((0.6, 0.8), (0.8, 0.8), (0.3, 0.4))


def fixed_friction(mu):
    band = Band(mu, mu, mu)
    return FrictionEstimate(
        band, band, band, "fixed control", "synthetic", "point input", "Phase 6B"
    )


def stop_controls():
    profile, _, roads = controlled_roads()
    params = Assumptions(0.8, 0.02)
    for name in ("G", "H"):
        (x,) = roads[name].stop_locations_m
        yield dict(
            road_id=name,
            distance_m=x,
            forward_window_m=10,
            **hill_start(BASE, fixed_friction(0.2), params, profile, x),
        )


def terrain_controls():
    roads = geometry_experiments()
    surface = SurfaceProfile(200, (RoadInterval(0, 200, "asphalt"),), ())
    for name in ("D", "E"):
        geometry, profile = roads[name]
        interval = FrictionInterval(
            name, 0, 200, BASE.tire, "asphalt", SurfaceState.dry(START, -5), fixed_friction(0.3)
        )
        yield (
            name,
            route_dynamics(
                BASE,
                [interval],
                surface,
                profile,
                geometry,
                START,
                kmh_to_mps(30),
                mode="synthetic",
                parameters=Assumptions(0.8, 0.02),
            ),
        )


def winter_road():
    road, profile, geometry, weather, histories = spatial_experiment()
    states = {x: h[-1].state for x, h in histories.items()}
    return road, profile, geometry, weather.timestamp[-1], states


def winter_run(
    road_data, vehicle=BASE, speed_kmh=30, *, mode="synthetic", parameters=None, snow_model=None
):
    surface, profile, geometry, time, states = road_data
    speed = kmh_to_mps(speed_kmh)
    intervals = friction_profile(
        "J", surface, states, vehicle.tire, time, mode=mode, speed_mps=speed
    )
    return intervals, route_dynamics(
        vehicle,
        intervals,
        surface,
        profile,
        geometry,
        time,
        speed,
        mode=mode,
        parameters=parameters,
        snow_model=snow_model,
    )
