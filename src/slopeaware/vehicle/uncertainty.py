from dataclasses import replace

import numpy as np

from slopeaware.friction.parameters import DIRECTIONS, Band
from slopeaware.friction.uncertainty import sample_bands

from .dynamics import dynamics

METRICS = (
    "available_traction_force_n",
    "normalized_traction_margin",
    "theoretical_grade_pct",
    "braking_distance_m",
    "combined_utilization",
)


def sampled_friction(estimate, draw):
    return replace(
        estimate,
        **{
            axis: Band(x, x, x) if np.isfinite(x) else Band()
            for axis, x in zip(DIRECTIONS, draw, strict=True)
        },
    )


def sample_dynamics(vehicle, sites, speed_mps, *, samples=2000, seed=42):
    """Share tire draws across sites with estimate, assumptions, grade and curvature."""
    bands = [getattr(f, axis) for f, *_ in sites for axis in DIRECTIONS]
    draws = sample_bands(bands, samples, seed)
    results = []
    for i, (estimate, params, grade, curvature) in enumerate(sites):
        values = {key: np.empty(samples) for key in METRICS}
        for j, draw in enumerate(draws[:, i * 3 : i * 3 + 3]):
            point = sampled_friction(estimate, draw)
            local = dynamics(vehicle, point, params, grade, curvature, speed_mps)
            for key in values:
                values[key][j] = local[key]
        results.append(values)
    return results


def statistics(values):
    """Empirical order statistics retain infinities without interpolating across them."""
    result = {"samples": len(values["combined_utilization"])}
    for field, data in values.items():
        known = data[~np.isnan(data)]
        result[field + "_mean"] = known.mean() if known.size else np.nan
        result[field + "_std"] = known.std() if known.size and np.isfinite(known).all() else np.nan
        quantiles = (
            np.quantile(known, [0, 0.05, 0.5, 0.95, 1], method="inverted_cdf")
            if known.size
            else [np.nan] * 5
        )
        for label, value in zip(("min", "p05", "median", "p95", "max"), quantiles, strict=True):
            result[f"{field}_{label}"] = value
        result[field + "_unknown_fraction"] = np.isnan(data).mean()
    u = values["combined_utilization"]
    result["unknown_scenario_fraction"] = np.isnan(u).mean()
    result["combined_exceeded_fraction_of_known"] = (
        (u[~np.isnan(u)] > 1 + 1e-12).mean() if np.any(~np.isnan(u)) else np.nan
    )
    distance = values["braking_distance_m"]
    known_distance = distance[~np.isnan(distance)]
    result["no_finite_stop_fraction"] = (
        np.isposinf(known_distance).mean() if known_distance.size else np.nan
    )
    return result
