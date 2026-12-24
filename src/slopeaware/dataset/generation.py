import json
import resource
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from slopeaware.friction.model import friction_profile
from slopeaware.friction.tires import TireConfiguration
from slopeaware.risk.constraints import PHYSICAL
from slopeaware.risk.monte_carlo import Settings, simulate
from slopeaware.surface.simulation import simulate_route
from slopeaware.surface.state import SurfaceParameters, SurfaceState
from slopeaware.vehicle.configuration import Assumptions, VehicleConfiguration
from slopeaware.vehicle.forces import kmh_to_mps
from slopeaware.vehicle.parameters import SYNTHETIC_UTILIZATION
from slopeaware.vehicle.snow_resistance import SnowModel

from .configuration import digest
from .features import extract
from .sampling import surface_profile, weather_history

RATES = {k: k + "_exceedance_rate" for k in (*PHYSICAL, "route")} | {
    "clearance": "clearance_exposure_rate",
    "no_finite_stop": "no_finite_stop_rate",
}
TARGETS = (
    *RATES.values(),
    "expected_min_traction_margin",
    "p05_min_traction_margin",
    "expected_max_combined_utilization",
    "p95_max_combined_utilization",
    "expected_exceeded_distance_m",
    "expected_exceeded_distance_ratio",
    "expected_max_continuous_exceeded_distance_m",
)


def quality(value, evaluable, coverage, cfg):
    if not np.isfinite(value):
        return "unresolved"
    if evaluable < cfg["minimum_evaluable"] or coverage < cfg["minimum_coverage"]:
        return "partial"
    return "eligible"


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def prepare_features(cfg, row, road):
    end = pd.Timestamp(row["analysis_time"])
    weather, events, weather_hash = weather_history(row, cfg)
    surface, trace = surface_profile(row, road[2], weather, events)
    params = SurfaceParameters(hourly_compaction_fraction=0, timestep_minutes=10)
    initial = {}
    for part in surface.intervals:
        if part.observation.observation_time is not None and np.isfinite(
            weather.air_temperature_c[0]
        ):
            initial[part.start_distance_m] = SurfaceState.dry(
                weather.timestamp[0], weather.air_temperature_c[0], params
            )
    histories = simulate_route(surface, weather, end, initial)
    states = {a: h[-1].state for a, h in histories.items()}
    features = extract(row, road, surface, weather, end, states)
    return features, end, surface, states, trace, weather_hash


def run_one(cfg, row, road):
    geometry, profile, _ = road
    features, end, surface, states, trace, weather_hash = prepare_features(cfg, row, road)
    v = VehicleConfiguration(
        row["vehicle_type"],
        row["drivetrain"],
        TireConfiguration(row["tire_type"], row["traction_device"]),
        row["transmission"],
        *cfg["presets"][row["vehicle_type"]],
    )
    speed = kmh_to_mps(row["speed_kmh"])
    sections = friction_profile(
        row["road_id"], surface, states, v.tire, end, mode="synthetic", speed_mps=speed
    )
    effective = cfg["resistance"] == "effective"
    model = (
        SnowModel("disabled")
        if effective
        else SnowModel(
            cfg["resistance"], k_underbody=0.1 if cfg["resistance"] == "synthetic_depth" else 0
        )
    )
    assumptions = (
        None
        if effective
        else Assumptions(SYNTHETIC_UTILIZATION[v.drivetrain], 0.012, rolling_basis="background")
    )
    result = simulate(
        v,
        sections,
        surface,
        profile,
        geometry,
        end,
        speed,
        parameters=assumptions,
        snow_model=model,
        mode="synthetic",
        **cfg.get("contact", {}),
        config=Settings(
            cfg["samples"], row["simulation_seed"], cfg["mc_batch_size"], cfg["uncertainty"]
        ),
    )
    route = result.route.copy()
    mixture = route.get("mixed_surface_policy") == "synthetic_mixture"
    unsupported = [
        s.estimate.uncertainty_reason
        for s in sections
        if s.estimate.mu_traction is None
        and not (mixture and s.as_record()["condition"] == "mixed")
    ]
    if mixture and route["unsupported_candidate_count"]:
        unsupported.append("unsupported dominant contact")
    targets = {k: route.pop(k) for k in TARGETS}
    status = quality(
        targets["route_exceedance_rate"],
        route["route_evaluable_sample_count"],
        route["route_coverage_ratio"],
        cfg,
    )
    t = result.trials
    for k in RATES:
        applicable = t[k + "_applicable"]
        n = int(applicable.sum())
        hit = t[k + "_exceeded"] & applicable
        route[k + "_applicable_sample_count"] = n
        route[k + "_lower_bound"] = hit.sum() / n if n else np.nan
        route[k + "_upper_bound"] = (hit | t[k + "_unknown"]).sum() / n if n else np.nan
    for name, values in (
        ("min_traction_margin", t.min_traction_margin),
        ("max_combined_utilization", t.max_combined_utilization),
        ("exceeded_distance_m", t.any_exceeded_distance_m[t.unknown_distance_m == 0]),
        ("exceeded_distance_ratio", t.exceeded_distance_ratio[t.unknown_distance_m == 0]),
        (
            "max_continuous_exceeded_distance_m",
            t.max_continuous_exceeded_distance_m[t.unknown_distance_m == 0],
        ),
    ):
        finite = values[np.isfinite(values)]
        route[name + "_finite_count"] = len(finite)
        route[name + "_mean_se"] = (
            finite.std() / np.sqrt(len(finite)) if len(finite) > 1 else np.nan
        )
    physical = digest(
        [
            row["geometry_hash"],
            profile.elevation_m.tolist(),
            weather_hash,
            str(surface),
            row["vehicle_id"],
            row["speed_kmh"],
        ]
    )
    meta = dict(
        weather_hash=weather_hash,
        physical_hash=physical,
        maintenance_events=trace,
        observations=json.dumps(
            [
                dict(
                    plowed=s.observation.is_plowed,
                    salted=s.observation.is_salted,
                    sanded=s.observation.is_sanded,
                )
                for s in surface.intervals
            ]
        ),
        surface_condition="|".join(s.as_record()["condition"] for s in sections),
        unsupported=bool(unsupported),
        unsupported_reason=" | ".join(unsupported),
        preset_mass_kg=v.vehicle_mass_kg,
        preset_clearance_mm=v.ground_clearance_mm,
        quality=status,
    )
    return dict(features=features, targets=targets, diagnostics=route, metadata=meta)


def worker(task):
    cfg, rows, road = task
    results = []
    for row in rows:
        start = perf_counter()
        try:
            result = run_one(cfg, row, road)
        except Exception as exc:
            result = dict(
                features={},
                targets={},
                metadata=dict(quality="failed"),
                diagnostics=dict(error=f"{type(exc).__name__}: {exc}"),
            )
        result.update(scenario_id=row["scenario_id"])
        result["diagnostics"].update(elapsed_s=perf_counter() - start, worker_peak_mib=peak_mib())
        results.append(result)
    return results
