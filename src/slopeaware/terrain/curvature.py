import numpy as np
from numpy.typing import NDArray

from .features import interval_grades, longest_run, run_bounds, segment_boundaries, steep_mask
from .geometry import RoadGeometry
from .profile import RoadProfile


def point_curvature(road: RoadGeometry) -> NDArray[np.float64]:
    """Signed inverse circumradius. Copy nearest estimate at endpoints; two points imply a line."""
    dx, dy = np.diff(road.x_m), np.diff(road.y_m)
    if len(dx) == 1:
        return np.zeros(2)
    chord = np.hypot(dx, dy)
    x, y = dx / chord, dy / chord
    sine = x[:-1] * y[1:] - y[:-1] * x[1:]
    span = np.hypot(dx[:-1] + dx[1:], dy[:-1] + dy[1:])
    if np.any(span <= 1e-12 * (chord[:-1] + chord[1:])):
        raise ValueError("Retraced three-point geometry has no defined circumcircle")
    # Ignore cross products below the precision of coordinate subtraction.
    scale = max(abs(road.x_m).max(), abs(road.y_m).max())
    noise = 8 * np.finfo(float).eps * (1 + scale / np.minimum(chord[:-1], chord[1:]))
    sine[abs(sine) <= noise] = 0
    return np.pad(2 * sine / span, 1, mode="edge")


def interval_curvature(road: RoadGeometry) -> NDArray[np.float64]:
    """Use the mean of adjacent point estimates as constant curvature on each interval."""
    k = point_curvature(road)
    return (k[:-1] + k[1:]) / 2


def sharp_mask(k, radius):
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Sharp radius must be positive and finite")
    return abs(k) >= (1 - 1e-10) / radius


def aligned_intervals(road, profile, boundaries):
    d = np.union1d(road.distance_m, boundaries)
    if profile is not None:
        road.check_length(profile)
        d = np.union1d(d, profile.distance_m[:-1])
    # Split existing intervals without fitting circles to interpolated chord points.
    k = interval_curvature(road)[np.searchsorted(road.distance_m, d[:-1], side="right") - 1]
    grades = None
    if profile is not None:
        grades = interval_grades(profile)[
            np.searchsorted(profile.distance_m, d[:-1], side="right") - 1
        ]
    return d, k, grades


def _statistics(d, k, grades, radius, threshold):
    ds = np.diff(d)
    length = d[-1] - d[0]
    sharp = sharp_mask(k, radius)
    maximum = abs(k).max()
    angle = np.rad2deg(k * ds)
    stats = dict(
        avg_abs_curvature_per_m=np.average(abs(k), weights=ds),
        max_abs_curvature_per_m=maximum,
        curvature_std_per_m=np.sqrt(np.average((k - np.average(k, weights=ds)) ** 2, weights=ds)),
        min_turn_radius_m=1 / maximum if maximum else np.inf,
        total_abs_heading_change_deg=abs(angle).sum(),
        net_heading_change_deg=angle.sum(),
        sharp_curve_distance_m=ds[sharp].sum(),
        sharp_curve_ratio=ds[sharp].sum() / length,
        max_continuous_sharp_curve_m=longest_run(d, sharp),
    )
    if grades is not None:
        steep = steep_mask(grades, threshold)
        both = steep & sharp
        stats.update(
            steep_curve_distance_m=ds[both].sum(),
            steep_curve_ratio=ds[both].sum() / length,
            steep_uphill_curve_distance_m=ds[both & (grades > 0)].sum(),
            steep_downhill_curve_distance_m=ds[both & (grades < 0)].sum(),
            max_continuous_steep_curve_m=longest_run(d, both),
            max_grade_on_sharp_curve_pct=abs(grades[sharp]).max() if sharp.any() else np.nan,
            max_curvature_on_steep_grade_per_m=abs(k[steep]).max() if steep.any() else np.nan,
        )
    return stats


def geometry_segment_features(
    road: RoadGeometry,
    profile: RoadProfile | None = None,
    segment_length_m: float = 50,
    sharp_radius_m: float = 50,
    steep_threshold_pct: float = 8,
) -> list[dict[str, float | int]]:
    """Conditional maxima are NaN if the conditioning region is absent."""
    bounds = segment_boundaries(road.distance_m[-1], segment_length_m)
    d, k, grades = aligned_intervals(road, profile, bounds)
    indices = np.searchsorted(d, bounds)
    return [
        dict(
            segment_id=i,
            start_distance_m=d[a],
            end_distance_m=d[b],
            length_m=d[b] - d[a],
            **_statistics(
                d[a : b + 1],
                k[a:b],
                None if grades is None else grades[a:b],
                sharp_radius_m,
                steep_threshold_pct,
            ),
        )
        for i, (a, b) in enumerate(zip(indices[:-1], indices[1:]))
    ]


def geometry_route_features(
    road: RoadGeometry,
    profile: RoadProfile | None = None,
    sharp_radius_m: float = 50,
    steep_threshold_pct: float = 8,
    min_turn_length_m: float = 5,
    min_turn_angle_deg: float = 5,
    min_curvature_per_m: float = 0.001,
) -> dict[str, float | int]:
    """Count qualifying same-sign runs, testing sharp subruns separately.

    Sinuosity is NaN for endpoint separation <= 1e-9 of length or 1 nm.
    Conditional maxima are NaN when their conditioning region is absent.
    """
    limits = np.array([min_turn_length_m, min_turn_angle_deg, min_curvature_per_m])
    if not np.isfinite(limits).all() or np.any(limits < 0):
        raise ValueError("Turn thresholds must be finite and nonnegative")
    d, k, grades = aligned_intervals(road, profile, [])
    stats = _statistics(d, k, grades, sharp_radius_m, steep_threshold_pct)
    separation = np.hypot(road.x_m[-1] - road.x_m[0], road.y_m[-1] - road.y_m[0])
    stats.update(
        total_distance_m=d[-1],
        sinuosity=d[-1] / separation if separation > 1e-9 * max(1, d[-1]) else np.nan,
        total_turning_angle_deg=stats["total_abs_heading_change_deg"],
        sharp_turn_count=0,
    )
    angle = np.rad2deg(abs(k) * np.diff(d))
    sharp = sharp_mask(k, sharp_radius_m)
    for name, sign in (("left", 1), ("right", -1)):
        active = (sign * k > 0) & (abs(k) >= min_curvature_per_m)
        stats[f"{name}_turn_count"] = 0
        stats[f"max_continuous_{name}_turn_m"] = 0.0
        for mask, key in ((active, f"{name}_turn_count"), (active & sharp, "sharp_turn_count")):
            for a, b in zip(*run_bounds(mask)):
                length = d[b] - d[a]
                if length >= min_turn_length_m and angle[a:b].sum() >= min_turn_angle_deg:
                    stats[key] += 1
                    if key != "sharp_turn_count":
                        field = f"max_continuous_{name}_turn_m"
                        stats[field] = max(stats[field], length)
    return stats
