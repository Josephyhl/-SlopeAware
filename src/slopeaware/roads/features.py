"""All distance ratios use full segment or route length, including unknown coverage.

Observation coverage requires at least one current action flag or elapsed time.
Conditional statistics without eligible observations are NaN. History is excluded.
"""

import numpy as np

from slopeaware.terrain.curvature import (
    aligned_intervals,
    geometry_route_features,
    geometry_segment_features,
    sharp_mask,
)
from slopeaware.terrain.features import (
    longest_run,
    route_features,
    segment_boundaries,
    segment_features,
    steep_mask,
)
from slopeaware.terrain.geometry import RoadGeometry
from slopeaware.terrain.profile import RoadProfile

from .attributes import SurfaceProfile
from .surface import SurfaceMaterial, surface_class


def forward_grade(profile: RoadProfile, distance_m: float, window_m: float = 10) -> float:
    """Clip to remaining distance. At the endpoint there is no forward grade."""
    if not np.isfinite(window_m) or window_m <= 0 or not 0 <= distance_m <= profile.distance_m[-1]:
        raise ValueError("Invalid stop or forward window")
    end = min(distance_m + window_m, profile.distance_m[-1])
    if end == distance_m:
        return np.nan
    a, b = np.interp([distance_m, end], profile.distance_m, profile.elevation_m)
    return 100 * (b - a) / (end - distance_m)


def _stops(profile, locations, threshold, window):
    if not np.isfinite(window) or window <= 0:
        raise ValueError("Invalid forward window")
    grades = np.array([forward_grade(profile, s, window) for s in locations or ()])
    steep = steep_mask(grades, threshold)
    up, down = grades > 1e-9, grades < -1e-9
    known = grades[np.isfinite(grades)]
    return dict(
        stop_sign_count=len(grades) if locations is not None else np.nan,
        uphill_stop_count=int(up.sum()) if locations is not None else np.nan,
        downhill_stop_count=int(down.sum()) if locations is not None else np.nan,
        steep_uphill_stop_count=int((steep & up).sum()) if locations is not None else np.nan,
        steep_downhill_stop_count=int((steep & down).sum()) if locations is not None else np.nan,
        max_uphill_grade_at_stop_pct=known.max(initial=0) if known.size else np.nan,
    )


def _statistics(d, k, grades, sections, threshold, radius, route):
    lengths = np.diff(d)
    total = d[-1] - d[0]
    result = {}

    def measure(name, mask, ratio=True):
        distance = lengths[mask].sum()
        result[name + "_distance_m"] = distance
        if ratio:
            result[name + "_ratio"] = distance / total

    materials = np.array([s.surface_material.value for s in sections])
    classes = np.array([surface_class(m) for m in materials])
    paved, unpaved, unknown = classes == "paved", classes == "unpaved", classes == "unknown"
    measure("paved", paved)
    measure("unpaved", unpaved)
    measure("unknown_surface", unknown)
    for m in SurfaceMaterial:
        if m != SurfaceMaterial.UNKNOWN:
            measure(m.value, materials == m.value)

    observations = [s.observation for s in sections]
    ownership = [s.attributes.is_private for s in sections]
    plowing = [o.is_plowed for o in observations]
    for names, values in [
        (("private", "public", "unknown_ownership"), ownership),
        (("plowed", "unplowed", "unknown_plowing"), plowing),
        (("salted", "unsalted", "unknown_salting"), [o.is_salted for o in observations]),
        (("sanded", "unsanded", "unknown_sanding"), [o.is_sanded for o in observations]),
        (
            ("winter_maintained", "winter_unmaintained", "unknown_winter_maintenance"),
            [s.policy.winter_maintenance for s in sections],
        ),
    ]:
        for name, state in zip(names, (True, False, None)):
            measure(name, np.array([value is state for value in values]))

    for name, values in [
        ("road_width_m", [s.attributes.road_width_m for s in sections]),
        ("hours_since_plowing", [o.hours_since_plowing for o in observations]),
    ]:
        data = np.asarray(values, dtype=float)
        valid = np.isfinite(data)
        measure(name.removesuffix("_m") + "_coverage", valid)
        result["avg_" + name] = (
            np.average(data[valid], weights=lengths[valid]) if valid.any() else np.nan
        )
        if name == "road_width_m":
            result["min_road_width_m"] = data[valid].min() if valid.any() else np.nan
        else:
            result["max_hours_since_plowing"] = data[valid].max() if valid.any() else np.nan
    observed = np.array(
        [
            any(
                v is not None
                for v in (
                    o.is_plowed,
                    o.is_salted,
                    o.is_sanded,
                    o.hours_since_plowing,
                    o.hours_since_salting,
                    o.hours_since_sanding,
                )
            )
            for o in observations
        ]
    )
    result["maintenance_observation_coverage_ratio"] = lengths[observed].sum() / total

    steep = steep_mask(grades, threshold)
    sharp = sharp_mask(k, radius)
    unplowed = np.array([v is False for v in plowing])
    missing = np.array([v is None for v in plowing])
    private = np.array([v is True for v in ownership])
    for name, mask in {
        "steep_paved": steep & paved,
        "steep_unpaved": steep & unpaved,
        "steep_gravel": steep & (materials == "gravel"),
        "steep_dirt": steep & (materials == "dirt"),
        "steep_private": steep & private,
        "steep_unplowed": steep & unplowed,
        "steep_uphill_unplowed": steep & unplowed & (grades > 0),
        "steep_downhill_unplowed": steep & unplowed & (grades < 0),
        "sharp_unpaved": sharp & unpaved,
        "sharp_unplowed": sharp & unplowed,
        "steep_curve_unpaved": steep & sharp & unpaved,
        "steep_curve_unplowed": steep & sharp & unplowed,
        "steep_unknown_surface": steep & unknown,
        "steep_unknown_plowing": steep & missing,
        "sharp_unknown_plowing": sharp & missing,
        "steep_curve_unknown_plowing": steep & sharp & missing,
    }.items():
        measure(name, mask, False)
    for name, mask in (("unpaved", unpaved), ("unplowed", unplowed)):
        field = f"longest_{name}_section_m" if route else f"max_continuous_{name}_distance_m"
        result[field] = longest_run(d, mask)
        result[f"max_grade_on_{name}_pct"] = abs(grades[mask]).max() if mask.any() else np.nan
    result["max_continuous_steep_unplowed_distance_m"] = longest_run(d, steep & unplowed)
    result["max_curvature_on_unpaved_per_m"] = abs(k[unpaved]).max() if unpaved.any() else np.nan
    if route:
        result["longest_private_section_m"] = longest_run(d, private)
        for name, mask in (
            ("surface", unknown),
            ("plowing", missing),
            ("ownership", np.array([v is None for v in ownership])),
        ):
            result[name + "_coverage_ratio"] = lengths[~mask].sum() / total
    return result


def _extract(surface, profile, geometry, bounds, threshold, radius, window, route):
    if (
        surface.road_length_m != geometry.distance_m[-1]
        or surface.road_length_m != profile.distance_m[-1]
    ):
        raise ValueError("All profiles must span the same distance")
    parts = surface.intervals
    starts = np.array([s.start_distance_m for s in parts])
    d, k, grades = aligned_intervals(geometry, profile, np.union1d(starts, bounds))
    ids = np.searchsorted(starts, d[:-1], side="right") - 1
    edges = np.searchsorted(d, bounds)
    for a, b in zip(edges[:-1], edges[1:]):
        sections = [parts[i] for i in ids[a:b]]
        stats = _statistics(d[a : b + 1], k[a:b], grades[a:b], sections, threshold, radius, route)
        locations = surface.stop_locations_m
        if locations is not None:
            locations = tuple(s for s in locations if d[a] <= s < d[b] or s == d[b] == d[-1])
        stats.update(_stops(profile, locations, threshold, window))
        yield stats


def surface_segment_features(
    surface: SurfaceProfile,
    profile: RoadProfile,
    geometry: RoadGeometry,
    segment_length_m: float = 50,
    steep_threshold_pct: float = 8,
    sharp_radius_m: float = 50,
    forward_window_m: float = 10,
) -> list[dict]:
    bounds = segment_boundaries(surface.road_length_m, segment_length_m)
    rows = _extract(
        surface,
        profile,
        geometry,
        bounds,
        steep_threshold_pct,
        sharp_radius_m,
        forward_window_m,
        False,
    )
    terrain = segment_features(profile, segment_length_m, steep_threshold_pct)
    curves = geometry_segment_features(
        geometry, profile, segment_length_m, sharp_radius_m, steep_threshold_pct
    )
    return [t | c | r for t, c, r in zip(terrain, curves, rows, strict=True)]


def surface_route_features(
    surface: SurfaceProfile,
    profile: RoadProfile,
    geometry: RoadGeometry,
    steep_threshold_pct: float = 8,
    sharp_radius_m: float = 50,
    forward_window_m: float = 10,
) -> dict:
    """Count changes in material or policy/action flags, including transitions to unknown."""
    bounds = [0, surface.road_length_m]
    row = next(
        _extract(
            surface,
            profile,
            geometry,
            bounds,
            steep_threshold_pct,
            sharp_radius_m,
            forward_window_m,
            True,
        )
    )
    parts = surface.intervals

    def status(s):
        o = s.observation
        return s.policy, o.is_plowed, o.is_salted, o.is_sanded

    row["surface_transition_count"] = sum(
        a.surface_material != b.surface_material for a, b in zip(parts, parts[1:])
    )
    row["maintenance_transition_count"] = sum(
        status(a) != status(b) for a, b in zip(parts, parts[1:])
    )
    return (
        route_features(profile, steep_threshold_pct)
        | geometry_route_features(geometry, profile, sharp_radius_m, steep_threshold_pct)
        | row
    )
