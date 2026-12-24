from collections.abc import Sequence

import numpy as np

from slopeaware.roads.attributes import SurfaceProfile
from slopeaware.roads.features import forward_grade
from slopeaware.terrain.curvature import aligned_intervals, sharp_mask
from slopeaware.terrain.features import segment_boundaries, steep_mask
from slopeaware.terrain.geometry import RoadGeometry
from slopeaware.terrain.profile import RoadProfile

from .model import FrictionInterval
from .parameters import DIRECTIONS


def _minimum(values, mask):
    known = values[mask & np.isfinite(values)]
    return known.min() if known.size else np.nan


def _statistics(values, widths, weights, direction):
    valid = np.isfinite(values)
    x, w = values[valid], weights[valid]
    total = weights.sum()
    result = {
        f"known_{direction}_coverage_ratio": np.clip(w.sum() / total, 0, 1),
        f"unknown_{direction}_distance_m": weights[~valid].sum(),
    }
    mean = np.average(x, weights=w) if x.size else np.nan
    order = np.argsort(x)
    cdf = np.cumsum(w[order])
    for q in (5, 10):
        result[f"p{q:02d}_mu_{direction}"] = (
            x[order[np.searchsorted(cdf, q / 100 * w.sum())]] if x.size else np.nan
        )
    result[f"min_mu_{direction}"] = x.min() if x.size else np.nan
    result[f"max_mu_{direction}"] = x.max() if x.size else np.nan
    result[f"avg_mu_{direction}"] = mean
    result[f"std_mu_{direction}"] = (
        np.sqrt(np.average((x - mean) ** 2, weights=w)) if x.size else np.nan
    )
    known = np.isfinite(widths)
    label = "friction" if direction == "traction" else direction
    result[f"avg_{label}_uncertainty_width"] = (
        np.average(widths[known], weights=weights[known]) if known.any() else np.nan
    )
    result[f"max_{label}_uncertainty_width"] = widths[known].max() if known.any() else np.nan
    return result


def friction_features(
    intervals: Sequence[FrictionInterval],
    surface: SurfaceProfile,
    profile: RoadProfile,
    geometry: RoadGeometry,
    *,
    segment_length_m: float = 50,
    steep_threshold_pct: float = 8,
    sharp_radius_m: float = 50,
    forward_window_m: float = 10,
) -> tuple[list[dict], dict]:
    """Return segment and route statistics. Generic stop and width fields use traction."""
    total = surface.road_length_m
    if (
        not intervals
        or intervals[0].start_distance_m != 0
        or intervals[-1].end_distance_m != total
        or geometry.distance_m[-1] != total
        or any(a.end_distance_m != b.start_distance_m for a, b in zip(intervals, intervals[1:]))
    ):
        raise ValueError("Include explicit unknown intervals for gaps")
    first = intervals[0]
    if any(
        (i.road_id, i.state.timestamp, i.tire) != (first.road_id, first.state.timestamp, first.tire)
        for i in intervals
    ):
        raise ValueError("Expected a single route, time and tire")
    bounds = segment_boundaries(total, segment_length_m)
    starts = np.array([i.start_distance_m for i in intervals])
    d, k, g = aligned_intervals(geometry, profile, np.union1d(starts, bounds))
    ids = starts.searchsorted(d[:-1], "right") - 1
    values, widths = {}, {}
    for direction in DIRECTIONS:
        bands = [getattr(i.estimate, direction) for i in intervals]
        values[direction] = np.array([b.central for b in bands], float)
        widths[direction] = np.array(
            [b.upper_bound - b.lower_bound if b.lower_bound is not None else np.nan for b in bands]
        )
    steep = steep_mask(g, steep_threshold_pct)
    up, down = g > 1e-9, g < -1e-9
    conditions = {
        "min_traction_on_uphill": ("traction", up),
        "min_braking_on_downhill": ("braking", down),
        "min_lateral_friction_on_curve": ("lateral", abs(k) > 1e-12),
        "min_traction_on_steep_uphill": ("traction", steep & up),
        "min_braking_on_steep_downhill": ("braking", steep & down),
        "min_lateral_friction_on_sharp_curve": ("lateral", sharp_mask(k, sharp_radius_m)),
    }
    stops = np.asarray(surface.stop_locations_m or ())
    stop_up = np.array([forward_grade(profile, x, forward_window_m) for x in stops]) > 1e-9
    at_stops = values["traction"][starts.searchsorted(stops, "right") - 1]

    def summarize(a, b):
        sl = slice(a, b)
        idx = ids[sl]
        weights = np.diff(d[a : b + 1])
        row = dict(start_distance_m=d[a], end_distance_m=d[b], length_m=d[b] - d[a])
        for direction in DIRECTIONS:
            row.update(
                _statistics(values[direction][idx], widths[direction][idx], weights, direction)
            )
        for key, (direction, mask) in conditions.items():
            relevant = mask[sl]
            samples = values[direction][idx]
            row[key] = _minimum(samples, relevant)
            row[key.removeprefix("min_") + "_coverage_ratio"] = (
                np.average(np.isfinite(samples[relevant]), weights=weights[relevant])
                if relevant.any()
                else np.nan
            )
        selected = (stops >= d[a]) & ((stops < d[b]) | ((stops == total) & (d[b] == total)))
        row["min_friction_at_stop"] = _minimum(at_stops, selected)
        row["min_traction_at_uphill_stop"] = _minimum(at_stops, selected & stop_up)
        row["stop_count"] = int(selected.sum()) if surface.has_stop_sign is not None else np.nan
        row["unknown_traction_stop_count"] = (
            int((selected & ~np.isfinite(at_stops)).sum())
            if (surface.has_stop_sign is not None)
            else np.nan
        )
        return row

    edges = d.searchsorted(bounds)
    segments = [
        dict(segment_id=i, **summarize(a, b)) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))
    ]
    route = summarize(0, len(d) - 1)
    route["total_distance_m"] = route.pop("length_m")
    return segments, route
