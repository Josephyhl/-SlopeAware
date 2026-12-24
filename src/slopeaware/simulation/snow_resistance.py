"""Synthetic Phase 6B.1 experiments."""

from dataclasses import asdict, replace

import numpy as np

from slopeaware.friction.model import estimate_friction
from slopeaware.simulation.roads import generate_road
from slopeaware.simulation.vehicle import (
    BASE,
    SPEEDS,
    VEHICLES,
    fixed_friction,
    winter_run,
)
from slopeaware.simulation.weather import START
from slopeaware.surface.state import SurfaceParameters, SurfaceState
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.dynamics import dynamics, hill_start
from slopeaware.vehicle.forces import kmh_to_mps
from slopeaware.vehicle.parameters import SYNTHETIC_UTILIZATION
from slopeaware.vehicle.sensitivity import SnowSite, sample_snow, sweep
from slopeaware.vehicle.snow_resistance import SnowModel, estimate_snow
from slopeaware.vehicle.uncertainty import statistics

DEPTH = SnowModel("synthetic_depth")
UNDER = replace(DEPTH, k_underbody=0.1)
BACKGROUND = Assumptions(0.8, 0.02, rolling_basis="background")
CLIMB = generate_road("constant_uphill", road_length_m=100, grade_pct=12)
GROUPS = ("tire", "snow", "combined")


def snow(fresh_cm, packed_cm=0, density=100):
    params = SurfaceParameters(fresh_density_kg_m3=density)
    return SurfaceState(
        START,
        -5,
        fresh_cm * density / 100,
        packed_cm * params.packed_density_kg_m3 / 100,
        0,
        0,
        parameters=params,
    )


def vehicle_info(v):
    return dict(
        vehicle_type=v.vehicle_type,
        vehicle_mass_kg=v.vehicle_mass_kg,
        ground_clearance_mm=v.ground_clearance_mm,
        drivetrain=v.drivetrain,
        transmission=v.transmission,
        tire_type=v.tire.tire_type,
        traction_device=v.tire.traction_device,
        vehicle_source="synthetic",
    )


def point(
    fresh_cm=10,
    packed_cm=0,
    density=100,
    clearance_mm=140,
    mass_kg=1500,
    mu=0.2,
    eta=0.8,
    crr=0.02,
    k_fresh=0.02,
    p_fresh=1,
    k_underbody=0,
    grade=12,
    *,
    constant_n=None,
    registry=False,
    start=False,
):
    v = replace(BASE, ground_clearance_mm=clearance_mm, vehicle_mass_kg=mass_kg)
    state = snow(fresh_cm, packed_cm, density)
    f = (
        estimate_friction(v.tire, "asphalt", state, mode="synthetic")
        if registry
        else fixed_friction(mu)
    )
    model = replace(DEPTH, k_fresh=k_fresh, p_fresh=p_fresh, k_underbody=k_underbody)
    params = replace(BACKGROUND, traction_utilization=eta, crr=crr)
    if constant_n is not None:
        model = SnowModel("constant")
        params = replace(params, snow_resistance_n=constant_n)
    r = dynamics(v, f, params, grade, 0, 5, state=state, snow_model=model)
    if start:
        r.update(hill_start(v, f, params, CLIMB, 0, state=state, snow_model=model))
    return (
        vehicle_info(v)
        | asdict(params)
        | asdict(model)
        | f.as_record()
        | r
        | dict(
            grade_pct=grade,
            speed_mps=5,
            curvature_per_m=0,
            surface_material="asphalt",
            resistance_strategy="C" if constant_n is not None else "B",
        )
    )


def controls():
    for p in (0.5, 1, 1.5, 2):
        model = replace(DEPTH, p_fresh=p)
        for h in range(31):
            yield dict(
                experiment="A" if p == 1 else "B",
                normal_force_n=10000,
                **asdict(model),
                **asdict(estimate_snow(snow(h), 10000, 140, model)),
            )
    for gap in (*range(100, 251, 25), None):
        yield dict(
            experiment="C",
            normal_force_n=10000,
            **asdict(UNDER),
            **asdict(estimate_snow(snow(20), 10000, gap, UNDER)),
        )
    for registry in (False, True):
        for label, fresh, packed in (("fresh", 12, 0), ("packed", 0, 4), ("partial", 6, 2)):
            yield dict(
                experiment="E_registry" if registry else "E_fixed",
                composition=label,
                **point(fresh, packed, registry=registry),
            )
    for mass in range(1000, 2501, 500):
        for force in (None, 200):
            yield dict(experiment="F", **point(mass_kg=mass, constant_n=force))


def sensitivity_rows():
    axes = {
        "fresh_cm": range(31),
        "packed_cm": range(31),
        "density": range(100, 301, 25),
        "clearance_mm": range(100, 301, 10),
        "mu": np.linspace(0.05, 0.5, 46),
        "eta": np.linspace(0.3, 1, 36),
        "crr": np.linspace(0, 0.05, 11),
        "k_fresh": np.linspace(0, 0.1, 21),
        "p_fresh": np.linspace(0.5, 2, 16),
        "k_underbody": np.linspace(0, 0.15, 16),
        "mass_kg": range(1000, 2501, 100),
        "grade": range(26),
    }
    for name, values in axes.items():
        baseline = (
            {"fresh_cm": 20, "k_underbody": 0.1}
            if name in ("clearance_mm", "k_underbody")
            else {"fresh_cm": 5}
        )
        if name == "packed_cm":
            baseline = {"fresh_cm": 0, "packed_cm": 10}
        if name == "p_fresh":
            baseline = {"fresh_cm": 20}
        if name == "density":
            baseline = {"density": 200, "fresh_cm": 5}
        if name == "fresh_cm":
            baseline = {"start": True, "fresh_cm": 5}
        for row in sweep(point, baseline, name, values):
            yield dict(experiment="D_H" if name == "fresh_cm" else "OAT", **row)
    for label, x, y, baseline in (
        ("I1", "fresh_cm", "grade", {}),
        ("I2", "fresh_cm", "mu", {}),
        ("I3", "fresh_cm", "clearance_mm", {"k_underbody": 0.1}),
        ("I4", "k_fresh", "eta", {}),
    ):
        for row in sweep(
            point, baseline, x, range(41) if label == "I3" else axes[x], second=(y, axes[y])
        ):
            yield dict(experiment=label, **row)


def route_runs(road):
    for name, v in VEHICLES.items():
        background = Assumptions(
            SYNTHETIC_UTILIZATION[v.drivetrain], 0.012, rolling_basis="background"
        )
        for speed in SPEEDS:
            for strategy, model, params in (
                ("effective", SnowModel(), None),
                ("depth", DEPTH, background),
                ("underbody", UNDER, background),
                ("zero", SnowModel(), background),
            ):
                _, (rows, _, summary, _) = winter_run(
                    road, v, speed, parameters=params, snow_model=model
                )
                first = rows[0]
                meta = (
                    vehicle_info(v)
                    | asdict(model)
                    | dict(
                        scenario_id=f"G_{name}_{speed}_{strategy}",
                        road_id="J",
                        vehicle_id=name,
                        speed_kmh=speed,
                        resistance_strategy=strategy,
                    )
                )
                common = {
                    k: first[k]
                    for k in (
                        "speed_mps",
                        "analysis_time",
                        "traction_utilization",
                        "rolling_basis",
                        "source",
                        "calibration_status",
                        "parameter_source",
                        "snow_parameter_source",
                        "snow_calibration_status",
                    )
                }
                yield meta, rows, meta | common | summary


def uncertainty_runs(road, samples=2000, seed=42):
    intervals, (rows, _, _, _) = winter_run(road)
    params = replace(BACKGROUND, traction_utilization=0.6, crr=0.012)
    sites = {}
    for x, i in zip((500, 750, 950), intervals, strict=True):
        r = next(r for r in rows if r["start_distance_m"] <= x < r["end_distance_m"])
        sites[str(x)] = SnowSite(i.state, i.estimate, r["grade_pct"], r["curvature_per_m"])
    sites["stress"] = replace(sites["500"], grade_pct=-35, curvature_per_m=0)
    sites["deep"] = replace(sites["500"], state=snow(14, 6))
    sites["range"] = replace(sites["500"], state=snow(38))
    for group in GROUPS:
        outputs = sample_snow(
            BASE,
            list(sites.values()),
            kmh_to_mps(30),
            params,
            UNDER,
            group,
            samples=samples,
            seed=seed,
        )
        for (label, site), values in zip(sites.items(), outputs, strict=True):
            meta = vehicle_info(BASE) | asdict(UNDER) | asdict(params) | site.friction.as_record()
            meta.pop("snow_resistance_n")
            yield (
                meta
                | dict(
                    scenario_id=f"MC_{label}_{group}",
                    site=label,
                    group=group,
                    seed=seed,
                    speed_kmh=30,
                    grade_pct=site.grade_pct,
                    curvature_per_m=site.curvature_per_m,
                    fresh_snow_depth_cm=site.state.fresh_snow_depth_cm,
                    packed_snow_depth_cm=site.state.packed_snow_depth_cm,
                    resistance_strategy="B",
                    **statistics(values),
                ),
                values,
            )
