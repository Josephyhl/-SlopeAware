from dataclasses import dataclass, replace
from itertools import islice
from time import perf_counter

import numpy as np
import pandas as pd

from slopeaware.friction import mixed_surface
from slopeaware.friction.model import simulate_friction
from slopeaware.friction.parameters import DIRECTIONS, REGISTRY
from slopeaware.friction.uncertainty import sample_bands
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.dynamics import operating_balance
from slopeaware.vehicle.features import route_dynamics
from slopeaware.vehicle.forces import calculate_normal_force
from slopeaware.vehicle.resistance import clearance
from slopeaware.vehicle.sensitivity import parameter_draws, scaled_state
from slopeaware.vehicle.snow_resistance import SnowModel, estimate_snow

from .aggregation import aggregate
from .constraints import ROAD, classify, interval_states
from .targets import spatial_targets, targets


@dataclass(frozen=True)
class Settings:
    n_samples: int = 2000
    random_seed: int = 42
    batch_size: int = 128
    uncertainty: str = "combined"
    tolerance: float = 1e-12
    frequency: float = 0.5
    independent_control: bool = False

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in (self.n_samples, self.batch_size)):
            raise ValueError("Invalid sample count or batch size")
        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError("Invalid seed")
        if not 0 <= self.frequency <= 1 or not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Invalid tolerance or reporting frequency")
        if self.uncertainty not in ("none", "tire", "snow", "combined"):
            raise ValueError("Invalid uncertainty group")


@dataclass
class Result:
    route: dict
    segments: pd.DataFrame
    stops: pd.DataFrame
    summary: pd.DataFrame
    trials: pd.DataFrame


def summarize(edges, locations, batches, frequency=0.5):
    parts = []
    totals = {}
    for trials, counts in batches:
        parts.append(trials)
        for key, count in counts.items():
            if key not in totals:
                totals[key] = count.copy()
            else:
                totals[key] += count
    trials = pd.concat(parts, ignore_index=True)
    trials.index.name = "trial_id"
    route, summary = targets(trials)
    segments, stops, critical = spatial_targets(edges, locations, totals, frequency)
    return Result(route | critical, segments, stops, summary, trials)


def _tire_draws(intervals, config, groups=None):
    contact_rng = np.random.default_rng([config.random_seed, 701])
    bands = [[getattr(section.estimate, k) for k in DIRECTIONS] for section in intervals]
    streams = [
        np.random.default_rng([config.random_seed, i] if i else config.random_seed)
        for i in range(len(bands) if config.independent_control else 1)
    ]
    for offset in range(0, config.n_samples, config.batch_size):
        n = min(config.batch_size, config.n_samples - offset)
        if groups:
            yield mixed_surface.draw_contacts(
                intervals,
                groups,
                n,
                streams[0],
                contact_rng,
                config.uncertainty in ("combined", "tire"),
            )
        elif config.uncertainty in ("none", "snow"):
            centers = np.array([[b.central for b in group] for group in bands], float)
            yield np.broadcast_to(centers, (n, *centers.shape))
        elif config.independent_control:
            yield np.stack(
                [sample_bands(group, n, rng) for group, rng in zip(bands, streams, strict=True)],
                axis=1,
            )
        else:
            yield sample_bands([b for group in bands for b in group], n, streams[0]).reshape(
                n, len(bands), 3
            )


def _snow_draws(draws, intervals, gap):
    values = np.empty((len(draws), len(intervals), 3))
    for j, (model, _, depth) in enumerate(draws):
        for i, interval in enumerate(intervals):
            state = scaled_state(interval.state, depth) if depth != 1 else interval.state
            remaining = clearance(state.total_snow_depth_cm, gap)["remaining_clearance_mm"]
            coeff = start = 0.0
            if model.mode in ("synthetic_depth", "evidence_only"):
                estimate = estimate_snow(state, None, gap, model)
                coeff = estimate.normalized_snow_resistance
                start = coeff * model.start_factor
            values[j, i] = coeff, start, remaining
    return values


def simulate(
    vehicle,
    intervals,
    surface,
    profile,
    geometry,
    analysis_time,
    speed_mps,
    *,
    parameters: Assumptions | None = None,
    snow_model=SnowModel(),
    mode="evidence_only",
    config=None,
    mixed_surface_policy="strict",
    weighting="equal",
    weights=None,
    registry=REGISTRY,
):
    """Evaluate a synchronized Phase 6A route under steady forward travel."""
    start = perf_counter()
    if config is None:
        config = Settings(uncertainty="none" if mode == "evidence_only" else "combined")
    if mode == "evidence_only" and config.uncertainty != "none":
        raise ValueError("Explicitly disable synthetic sampling in evidence-only mode")
    mixed_surface.validate_policy(mixed_surface_policy, weighting, weights)
    if mode != "synthetic" and mixed_surface_policy != "strict":
        raise ValueError("Mixed scenarios require synthetic mode")
    groups = []
    if mode == "synthetic":
        groups = [
            mixed_surface.candidates(s, speed_mps, weighting, weights, registry) for s in intervals
        ]
    mixture = mixed_surface_policy == "synthetic_mixture" and any(groups)
    if mixture and config.independent_control:
        raise ValueError("Contact mixtures require shared route draws")
    if mixed_surface_policy == "scenario_bounds":
        intervals = [
            replace(s, estimate=mixed_surface.envelope(g)) if g else s
            for s, g in zip(intervals, groups, strict=True)
        ]
    rows, _, _, stops = route_dynamics(
        vehicle,
        intervals,
        surface,
        profile,
        geometry,
        analysis_time,
        speed_mps,
        parameters=parameters,
        snow_model=snow_model,
        mode=mode,
    )
    edges = np.array([r["start_distance_m"] for r in rows] + [surface.road_length_m])
    locations = surface.stop_locations_m
    starts = np.array([i.start_distance_m for i in intervals])
    ids = starts.searchsorted(edges[:-1], "right") - 1
    stop_ids = starts.searchsorted(locations or (), "right") - 1
    stop_grade = np.array([s["hill_start_grade_pct"] for s in stops or ()])
    grade = np.array([r["grade_pct"] for r in rows])
    curve = np.array([r["curvature_per_m"] for r in rows])
    normal = np.array([r["normal_force_per_kg"] for r in rows])
    side = np.array([r["lateral_acceleration_required_mps2"] for r in rows])
    # Effective rolling can vary by interval. Its common draw scales nominal local values.
    variable = parameters is None
    if variable:
        parameters = Assumptions(rows[0]["traction_utilization"], 1.0)
    rolling = np.array([r["crr"] for r in rows], float) if variable else 1.0
    stop_roll = np.array([r["crr"] for r in stops or ()], float) if variable else 1.0
    scenarios = parameter_draws(
        parameters, snow_model, config.uncertainty, config.n_samples, config.random_seed
    )

    def batches():
        for mu in _tire_draws(intervals, config, groups if mixture else None):
            draws = list(islice(scenarios, len(mu)))
            eta = np.array([p.traction_utilization for _, p, _ in draws], float)[:, None]
            crr = np.array([p.crr for _, p, _ in draws], float)[:, None]
            snow = _snow_draws(draws, intervals, vehicle.ground_clearance_mm)

            def balance(indices, grades, normals, roll, acceleration, starting):
                added = snow[:, indices, int(starting)]
                if snow_model.mode == "constant" and parameters.snow_resistance_n != 0:
                    force = parameters.snow_resistance_n
                    mass = vehicle.vehicle_mass_kg
                    added = np.nan if force is None or mass is None else force / (mass * normals)
                if not speed_mps and not starting:
                    added = np.zeros_like(added)
                    roll = 0.0
                return operating_balance(
                    grades / 100,
                    roll,
                    added,
                    eta,
                    mu[:, indices, 0],
                    mu[:, indices, 1],
                    mu[:, indices, 2],
                    normals,
                    acceleration,
                )

            _, _, margin, decel, fx, _, _, _, uy, u = balance(
                ids, grade, normal, crr * rolling, side, False
            )
            states = interval_states(
                fx, margin, decel, uy, u, snow[:, ids, 2], speed_mps, grade, curve, config.tolerance
            )
            events = None
            if locations is not None:
                stop_normal = calculate_normal_force(1, np.nan_to_num(stop_grade))
                stop_balance = balance(
                    stop_ids, stop_grade, stop_normal, crr * stop_roll, 0.0, True
                )
                events = classify(-stop_balance[2], True, config.tolerance)
                states["stop_locations"] = locations
            yield aggregate(edges, states, events, margin, u)

    result = summarize(edges, locations, batches(), config.frequency)
    for field in (
        "grade_pct",
        "curvature_per_m",
        "surface_material",
        "condition",
        "fresh_snow_depth_cm",
        "packed_snow_depth_cm",
        "is_plowed",
    ):
        result.segments[field] = [r[field] for r in rows]
    result.segments["mean_applicable_constraint_count"] = sum(
        1 - result.segments[f"interval_{k}_not_applicable_sample_count"] / config.n_samples
        for k in ROAD
    )
    for field in ("unknown", "exceeded"):
        result.segments[f"mean_{field}_constraint_count"] = sum(
            result.segments[f"interval_{k}_{field}_sample_count"] / config.n_samples for k in ROAD
        )
    result.stops["hill_start_grade_pct"] = stop_grade
    if groups:
        result.route.update(
            mixed_surface.diagnostics(groups, intervals, mixed_surface_policy, weighting)
        )
    result.route["runtime_s"] = perf_counter() - start
    return result


def historical_targets(
    vehicle,
    road_id,
    surface,
    profile,
    geometry,
    weather,
    analysis_time,
    initial_states,
    speed_mps,
    *,
    mode="evidence_only",
    events=None,
    materials=None,
    registry=REGISTRY,
    **options,
):
    intervals = simulate_friction(
        road_id,
        surface,
        weather,
        analysis_time,
        initial_states,
        vehicle.tire,
        mode=mode,
        events=events,
        materials=materials,
        registry=registry,
        speed_mps=speed_mps,
    )
    return simulate(
        vehicle,
        intervals,
        surface,
        profile,
        geometry,
        analysis_time,
        speed_mps,
        mode=mode,
        registry=registry,
        **options,
    )
