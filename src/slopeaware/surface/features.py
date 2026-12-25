from collections.abc import Mapping

import numpy as np

from slopeaware.roads.attributes import SurfaceProfile
from slopeaware.roads.features import forward_grade
from slopeaware.terrain.curvature import aligned_intervals, sharp_mask
from slopeaware.terrain.features import longest_run, segment_boundaries, steep_mask
from slopeaware.terrain.geometry import RoadGeometry
from slopeaware.terrain.profile import RoadProfile

from .classification import classify
from .state import SurfaceState


def surface_state_features(
    surface: SurfaceProfile,
    profile: RoadProfile,
    geometry: RoadGeometry,
    states: Mapping[float, SurfaceState],
    *,
    segment_length_m: float = 50,
    steep_threshold_pct: float = 8,
    sharp_radius_m: float = 50,
    forward_window_m: float = 10,
) -> tuple[list[dict], dict]:
    """Summarize a synchronized snapshot. Missing interval keys have unknown conditions."""
    if (
        len({s.timestamp for s in states.values()}) > 1
        or surface.road_length_m != geometry.distance_m[-1]
    ):
        raise ValueError("Snapshot times and route lengths must agree")
    starts = np.array([s.start_distance_m for s in surface.intervals])
    sections = [states.get(a) for a in starts]
    flags = [classify(s) if s else {"condition": "unknown"} for s in sections]
    bounds = segment_boundaries(surface.road_length_m, segment_length_m)
    d, k, g = aligned_intervals(geometry, profile, np.union1d(starts, bounds))
    ids = starts.searchsorted(d[:-1], "right") - 1
    steep = steep_mask(g, steep_threshold_pct)
    sharp = sharp_mask(k, sharp_radius_m)

    def flag(name):
        return np.array([bool(f.get(name)) for f in flags])

    ice = flag("has_ice")
    snow = flag("has_fresh_snow") | flag("has_packed_snow")
    unknown = np.array([f["condition"] == "unknown" for f in flags])
    icy, snowy = ice[ids], snow[ids]
    masks = {
        "dry": np.array([f["condition"] == "dry" for f in flags])[ids],
        "wet": flag("has_liquid_water")[ids],
        "snow_covered": snowy,
        "packed_snow": flag("has_packed_snow")[ids],
        "icy": icy,
        "slush": flag("has_mixed_water_and_snow")[ids],
        "unknown_surface_state": unknown[ids],
        "steep_snow": steep & snowy,
        "steep_uphill_snow": steep & snowy & (g > 0),
        "steep_downhill_snow": steep & snowy & (g < 0),
        "steep_ice": steep & icy,
        "steep_uphill_ice": steep & icy & (g > 0),
        "steep_downhill_ice": steep & icy & (g < 0),
        "sharp_ice": sharp & icy,
        "sharp_snow": sharp & snowy,
        "steep_curve_ice": steep & sharp & icy,
        "steep_curve_snow": steep & sharp & snowy,
    }
    metrics = {}
    for key, attr in [
        ("surface_temperature_c", "surface_temperature_c"),
        ("snow_depth_cm", "total_snow_depth_cm"),
        ("ice_thickness_mm", "ice_thickness_mm"),
        ("surface_water_mm", "liquid_water_mm"),
        ("packed_snow_depth_cm", "packed_snow_depth_cm"),
    ]:
        metrics[key] = np.array([getattr(s, attr) if s else None for s in sections], float)[ids]
    stops = np.array(surface.stop_locations_m or ())
    at = starts.searchsorted(stops, "right") - 1
    grades = np.array([forward_grade(profile, x, forward_window_m) for x in stops])
    uphill = (grades > 0) & steep_mask(grades, steep_threshold_pct)
    lengths = np.diff(d)

    def summarize(a, b):
        sl = slice(a, b)
        weights = lengths[sl]
        result = {"start_distance_m": d[a], "end_distance_m": d[b], "length_m": d[b] - d[a]}
        for key, mask in masks.items():
            result[key + "_distance_m"] = weights[mask[sl]].sum()
        for key, values in metrics.items():
            data = values[sl]
            valid = np.isfinite(data)
            result["avg_" + key] = (
                np.average(data[valid], weights=weights[valid]) if valid.any() else np.nan
            )
            result["max_" + key] = data[valid].max() if valid.any() else np.nan
            if key == "surface_temperature_c":
                result["min_" + key] = data[valid].min() if valid.any() else np.nan
        selected = (stops >= d[a]) & ((stops < d[b]) | ((stops == d[b]) & (d[b] == d[-1])))
        for key, mask in (("ice", icy), ("snow", snowy)):
            chosen = mask[sl]
            label = "icy" if key == "ice" else "snow"
            result[f"max_continuous_{label}_distance_m"] = longest_run(d[a : b + 1], chosen)
            result[f"max_grade_on_{key}_pct"] = abs(g[sl][chosen]).max() if chosen.any() else np.nan
            result[f"max_curvature_on_{key}_per_m"] = (
                abs(k[sl][chosen]).max() if chosen.any() else np.nan
            )
        for key, mask in (
            ("icy", ice[at]),
            ("snow_covered", snow[at]),
            ("steep_uphill_icy", ice[at] & uphill),
            ("steep_uphill_snow", snow[at] & uphill),
            ("unknown_surface_state", unknown[at]),
        ):
            result[key + "_stop_count"] = (
                int((selected & mask).sum()) if surface.has_stop_sign is not None else np.nan
            )
        return result

    edges = d.searchsorted(bounds)
    return [
        dict(segment_id=i, **summarize(a, b)) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))
    ], summarize(0, len(d) - 1)
