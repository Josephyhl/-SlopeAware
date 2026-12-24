"""Paired synthetic accessibility controls and route comparisons."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from slopeaware.friction.model import FrictionInterval, friction_profile
from slopeaware.friction.parameters import Band
from slopeaware.risk.aggregation import aggregate
from slopeaware.risk.constraints import State
from slopeaware.risk.monte_carlo import Settings, simulate, summarize
from slopeaware.roads.attributes import RoadInterval, SurfaceProfile
from slopeaware.simulation.geometry import generate_geometry, geometry_experiments
from slopeaware.simulation.roads import generate_road
from slopeaware.simulation.snow_resistance import UNDER, vehicle_info
from slopeaware.simulation.surface_state import surface_experiments
from slopeaware.simulation.vehicle import BASE, SPEEDS, VEHICLES, fixed_friction, winter_road
from slopeaware.simulation.weather import START
from slopeaware.surface.state import SurfaceState
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.forces import kmh_to_mps
from slopeaware.vehicle.parameters import SYNTHETIC_UTILIZATION
from slopeaware.vehicle.snow_resistance import SnowModel

VERSION = "6C.1"


@dataclass
class Case:
    name: str
    vehicle_id: str
    weather: str
    speed: int
    inputs: tuple
    parameters: Assumptions
    model: SnowModel
    config: Settings

    def run(self):
        return simulate(
            *self.inputs,
            kmh_to_mps(self.speed),
            parameters=self.parameters,
            snow_model=self.model,
            mode="synthetic",
            config=self.config,
        )

    def metadata(self):
        vehicle, sections, *_ = self.inputs
        return vehicle_info(vehicle) | dict(
            scenario_id=self.name,
            road_id=sections[0].road_id,
            vehicle_id=self.vehicle_id,
            weather_id=self.weather,
            analysis_time=sections[0].state.timestamp,
            speed_kmh=self.speed,
            n_samples=self.config.n_samples,
            random_seed=self.config.random_seed,
            uncertainty=self.config.uncertainty,
            resistance_strategy=self.model.mode,
            rolling_basis=self.parameters.rolling_basis,
            crr=self.parameters.crr,
            traction_utilization=self.parameters.traction_utilization,
            model_version=VERSION,
            parameter_source=sections[0].estimate.parameter_source,
            simulation_mode="synthetic",
            independent_control=self.config.independent_control,
            batch_size=self.config.batch_size,
            tolerance=self.config.tolerance,
        )


def straight(segments):
    length = sum(x for x, _ in segments)
    settings = dict(road_length_m=length, sampling_interval_m=length)
    profile = generate_road("custom", segments=segments, **settings)
    geometry = generate_geometry("straight", **settings)
    return geometry, profile


def asphalt(length):
    return SurfaceProfile(length, (RoadInterval(0, length, "asphalt"),), ())


def control(label, config=Settings(), speed=20):
    roads = {
        "A": [(50, 0)],
        "B": [(50, 20)],
        "C": [(50, 12)],
        "D1": [(50, 12), (50, 12)],
        "D2": [(50, 12), (50, 12)],
        "J1": [(300, 0), (10, 20), (690, 0)],
        "J2": [(300, 0), (300, 20), (400, 0)],
    }
    probabilistic = label in ("C", "D1", "D2")
    mu = fixed_friction(0.15)
    eta = 1.0 if probabilistic else 0.8
    if label in ("G_D", "G_E"):
        geometry, profile = geometry_experiments()[label[-1]]
        band = Band(0.30, 0.21, 0.39)
        mu = replace(
            fixed_friction(0.30),
            traction=band,
            braking=band,
            lateral=band,
            parameter_source="synthetic terrain bands",
        )
        probabilistic = True
    else:
        geometry, profile = straight(roads[label])
        if probabilistic:
            mu = replace(
                mu, traction=Band(0.2, 0.1, 0.3), parameter_source="synthetic uniform control"
            )
    length = geometry.distance_m[-1]
    bounds = (0, 50, 100) if label in ("D1", "D2") else (0, length)
    state = SurfaceState.dry(START, -5)
    sections = [
        FrictionInterval(label, a, b, BASE.tire, "asphalt", state, mu)
        for a, b in zip(bounds, bounds[1:])
    ]
    cfg = replace(
        config, uncertainty="tire" if probabilistic else "none", independent_control=label == "D2"
    )
    inputs = (BASE, sections, asphalt(length), profile, geometry, START)
    return Case(
        label if not label.startswith("G") else f"{label}_{speed}",
        "fwd_sedan",
        "dry",
        speed,
        inputs,
        Assumptions(eta, 0.02, rolling_basis="background"),
        SnowModel(),
        cfg,
    )


def winter_case(
    road, vehicle_id="fwd_sedan", speed=30, config=Settings(), *, name=None, weather="recent"
):
    vehicle = VEHICLES[vehicle_id]
    surface, profile, geometry, time, states = road
    sections = friction_profile(
        "J" if name is None else "H",
        surface,
        states,
        vehicle.tire,
        time,
        mode="synthetic",
        speed_mps=kmh_to_mps(speed),
    )
    params = Assumptions(
        SYNTHETIC_UTILIZATION[vehicle.drivetrain], 0.012, rolling_basis="background"
    )
    return Case(
        name or f"I_{vehicle_id}_{speed}",
        vehicle_id,
        weather,
        speed,
        (vehicle, sections, surface, profile, geometry, time),
        params,
        UNDER,
        config,
    )


def cases(config=Settings()):
    for key in ("A", "B", "C", "D1", "D2", "J1", "J2"):
        yield control(key, config)
    for speed in (20, 30, 40):
        for key in ("G_D", "G_E"):
            yield control(key, replace(config, random_seed=config.random_seed + 1), speed)
    geometry, profile = geometry_experiments()["D"]
    experiments = surface_experiments()
    for key, label in (
        ("H1", "one_hour"),
        ("H2", "twelve_hours"),
        ("B", "none"),
        ("I_none", "unknown_no_action"),
        ("I_late", "unknown_late_action"),
    ):
        state = experiments[key].run()[-1].state
        road = asphalt(200), profile, geometry, state.timestamp, {0: state}
        yield winter_case(
            road,
            speed=20,
            config=replace(config, random_seed=config.random_seed + 2),
            name="H_" + label,
            weather="recent",
        )
    road = winter_road()
    for vehicle_id in VEHICLES:
        for speed in SPEEDS:
            yield winter_case(
                road, vehicle_id, speed, replace(config, random_seed=config.random_seed + 3)
            )


def fixture(label):
    start = perf_counter()
    if label == "E":
        edges = np.array([0, 100, 150, 200, 250, 500])
        traction = np.array([[0, 1, 1, 0, 0]])
        corner = np.array([[0, 0, 1, 1, 0]])
    elif label == "F":
        edges = np.array([0, 50, 100])
        traction = np.array([[0, 0], [1, 0], [0, -1], [1, -1]])
        corner = np.full_like(traction, State.NOT_APPLICABLE)
    else:
        raise ValueError("Invalid fixture")
    na = np.full_like(traction, State.NOT_APPLICABLE)
    states = dict(
        traction=traction,
        cornering=corner,
        braking=na,
        combined=na,
        clearance=na,
        no_finite_stop=na,
    )
    missing = np.full(traction.shape, np.nan)
    batch = aggregate(edges, states, np.empty((len(traction), 0)), missing, missing)
    result = summarize(edges, (), [batch])
    result.route["runtime_s"] = perf_counter() - start
    meta = dict(
        scenario_id=label,
        road_id=label,
        n_samples=len(traction),
        model_version=VERSION,
        simulation_mode="fixture",
        parameter_source="constraint fixture",
    )
    return meta, result
