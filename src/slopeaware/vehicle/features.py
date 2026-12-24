from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from math import fsum, isnan, nan

import numpy as np

from slopeaware.friction.model import FrictionInterval, Mode, simulate_friction
from slopeaware.roads.attributes import SurfaceProfile
from slopeaware.terrain.curvature import aligned_intervals
from slopeaware.terrain.features import segment_boundaries
from slopeaware.terrain.geometry import RoadGeometry
from slopeaware.terrain.profile import RoadProfile
from slopeaware.weather.profile import utc

from .configuration import Assumptions, VehicleConfiguration
from .dynamics import dynamics, hill_start
from .parameters import synthetic_assumptions

EXTREMA = {
    "max_snow_resistance_n": "snow_resistance_n",
    "min_traction_margin_n": "net_traction_margin_n",
    "min_normalized_traction_margin": "normalized_traction_margin",
    "max_required_traction_mu": "required_traction_mu",
    "max_theoretical_grade_pct": "theoretical_grade_pct",
    "min_theoretical_grade_pct": "theoretical_grade_pct",
    "max_local_grade_pct": "grade_pct",
    "min_braking_deceleration_mps2": "braking_deceleration_mps2",
    "max_braking_distance_m": "braking_distance_m",
    "max_lateral_utilization": "lateral_utilization",
    "max_combined_utilization": "combined_utilization",
    "min_combined_margin": "combined_margin",
    "max_snow_clearance_ratio": "snow_clearance_ratio",
    "min_remaining_clearance_mm": "remaining_clearance_mm",
}
CONSTRAINTS = {
    "traction_deficit": ("normalized_traction_margin", lambda x: x < 0),
    "braking_deficit": ("braking_deceleration_mps2", lambda x: x <= 0),
    "lateral_capacity_exceeded": ("lateral_utilization", lambda x: x > 1 + 1e-12),
    "combined_capacity_exceeded": ("combined_utilization", lambda x: x > 1 + 1e-12),
    "clearance_exceeded": ("remaining_clearance_mm", lambda x: x < 0),
}


def summarize(rows, stops):
    a, b = rows[0]["start_distance_m"], rows[-1]["end_distance_m"]
    total = b - a
    result = dict(start_distance_m=a, end_distance_m=b, length_m=total)
    rolling = [r["crr"] for r in rows if r["crr"] is not None]
    result.update(crr_min=min(rolling, default=nan), crr_max=max(rolling, default=nan))
    for label, field in EXTREMA.items():
        observed = [r for r in rows if not isnan(r[field])]
        select = min if label.startswith("min_") else max
        limiting = select(observed, key=lambda r: r[field], default={})
        result[label] = limiting.get(field, nan)
        result[label + "_start_m"] = limiting.get("start_distance_m", nan)
        result[label + "_end_m"] = limiting.get("end_distance_m", nan)
        result[field + "_coverage_ratio"] = fsum(r["length_m"] for r in observed) / total
    for label, (field, predicate) in CONSTRAINTS.items():
        known = [r for r in rows if not isnan(r[field])]
        result[label + "_distance_m"] = (
            fsum(r["length_m"] for r in known if predicate(r[field])) if known else nan
        )
    required = (
        "normalized_traction_margin",
        "braking_deceleration_mps2",
        "lateral_utilization",
        "combined_utilization",
    )
    covered = fsum(r["length_m"] for r in rows if all(not isnan(r[f]) for f in required))
    result["dynamics_coverage_ratio"] = min(1.0, covered / total)
    result["unknown_dynamics_distance_m"] = max(0, total - covered)
    result["stop_count"] = len(stops) if stops is not None else nan
    for field in ("hill_start_margin_n", "hill_start_margin_normalized"):
        valid = [s for s in stops or () if not isnan(s[field])]
        worst = min(valid, key=lambda s: s[field], default={})
        result["min_" + field] = worst.get(field, nan)
        result["min_" + field + "_at_m"] = worst.get("distance_m", nan)
        result[field + "_coverage_ratio"] = len(valid) / len(stops) if stops else nan
    return result


def route_dynamics(
    vehicle: VehicleConfiguration,
    friction: Sequence[FrictionInterval],
    surface: SurfaceProfile,
    profile: RoadProfile,
    geometry: RoadGeometry,
    analysis_time: datetime,
    speed_mps: float,
    *,
    mode: Mode = "evidence_only",
    parameters: Assumptions | None = None,
    segment_length_m: float = 50,
    forward_window_m: float = 10,
    snow_model=None,
    requested_acceleration_mps2: float = 0.0,
):
    """Evaluate a synchronized Phase 6A profile, retaining exact spatial intersections."""
    end = surface.road_length_m
    cutoff = utc(analysis_time)
    if (
        mode == "evidence_only"
        and snow_model
        and snow_model.mode not in ("disabled", "evidence_only")
    ):
        raise ValueError("Uncalibrated snow model")
    if mode not in ("synthetic", "evidence_only"):
        raise ValueError("Invalid mode")
    if (
        not friction
        or friction[0].start_distance_m != 0
        or friction[-1].end_distance_m != end
        or (
            geometry.distance_m[-1] != end
            or any(a.end_distance_m != b.start_distance_m for a, b in zip(friction, friction[1:]))
        )
    ):
        raise ValueError("Expected full coverage including explicit unknown intervals")
    for row in friction:
        if (
            row.state.timestamp != cutoff
            or row.tire != vehicle.tire
            or row.road_id != friction[0].road_id
        ):
            raise ValueError("Inconsistent time, road or tire")
        if (
            mode == "evidence_only"
            and row.estimate.calibration_status != "calibrated"
            and any(
                band.lower_bound is not None
                for band in (row.estimate.traction, row.estimate.lateral, row.estimate.braking)
            )
        ):
            raise ValueError("Evidence-only runs cannot use uncalibrated friction")
    bounds = segment_boundaries(end, segment_length_m)
    starts = np.array([x.start_distance_m for x in friction])
    material_starts = np.array([s.start_distance_m for s in surface.intervals])
    edges = np.unique(np.r_[bounds, starts, material_starts, surface.stop_locations_m or ()])
    d, k, g = aligned_intervals(geometry, profile, edges)
    ids = starts.searchsorted(d[:-1], "right") - 1

    def inputs(index):
        interval = friction[index]
        details = interval.as_record()
        if parameters is not None:
            params = parameters
        elif snow_model and snow_model.mode == "evidence_only":
            params = Assumptions(None, None, None, "unsupported", rolling_basis="background")
        elif mode == "synthetic":
            params = synthetic_assumptions(vehicle, interval.surface_material, details["condition"])
        else:
            params = Assumptions(None, None, None, "unsupported")
        return params, details | asdict(params)

    configurations = [inputs(i) for i in range(len(friction))]
    rows = []
    for a, b, grade, curve, index in zip(d[:-1], d[1:], g, k, ids):
        interval = friction[index]
        params, record = configurations[index]
        section = surface.intervals[material_starts.searchsorted(a, "right") - 1]
        if section.surface_material != interval.surface_material:
            raise ValueError("Material mismatch")
        obs = max(
            (
                o
                for o in (section.observation, *section.history)
                if o.observation_time is not None and utc(o.observation_time) <= cutoff
            ),
            key=lambda o: utc(o.observation_time),
            default=None,
        )
        metrics = dynamics(
            vehicle,
            interval.estimate,
            params,
            grade,
            curve,
            speed_mps,
            requested_acceleration_mps2=requested_acceleration_mps2,
            state=interval.state,
            snow_model=snow_model,
        )
        rows.append(
            record
            | metrics
            | dict(
                start_distance_m=a,
                end_distance_m=b,
                length_m=b - a,
                grade_pct=grade,
                curvature_per_m=curve,
                speed_mps=speed_mps,
                requested_acceleration_mps2=requested_acceleration_mps2,
                is_plowed=obs.is_plowed if obs else None,
                maintenance_observation_time=obs.observation_time if obs else None,
                reported_hours_since_plowing=obs.hours_since_plowing if obs else None,
            )
        )
    stops = [] if surface.has_stop_sign is not None else None
    for x in surface.stop_locations_m or ():
        index = starts.searchsorted(x, "right") - 1
        params, record = configurations[index]
        stops.append(
            record
            | dict(distance_m=x, forward_window_m=forward_window_m)
            | hill_start(
                vehicle,
                friction[index].estimate,
                params,
                profile,
                x,
                forward_window_m,
                snow_model=snow_model,
                state=friction[index].state,
            )
        )
    segments = []
    idx = d.searchsorted(bounds)
    for i, (a, b) in enumerate(zip(idx[:-1], idx[1:])):
        subset = (
            None
            if stops is None
            else [
                s for s in stops if d[a] <= s["distance_m"] < d[b] or s["distance_m"] == d[b] == end
            ]
        )
        segments.append(dict(segment_id=i, **summarize(rows[a:b], subset)))
    return rows, segments, summarize(rows, stops), stops


def historical_dynamics(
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
    **kwargs,
):
    intervals = simulate_friction(
        road_id,
        surface,
        weather,
        analysis_time,
        initial_states,
        vehicle.tire,
        mode=mode,
        speed_mps=speed_mps,
        events=events,
        materials=materials,
    )
    return route_dynamics(
        vehicle,
        intervals,
        surface,
        profile,
        geometry,
        analysis_time,
        speed_mps,
        mode=mode,
        **kwargs,
    )
