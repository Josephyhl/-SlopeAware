import numpy as np
from numpy.typing import NDArray

from .profile import RoadProfile


def interval_grades(profile: RoadProfile) -> NDArray[np.float64]:
    """Grade i spans distance[i] to distance[i+1], with no extra endpoint value."""
    return 100 * np.diff(profile.elevation_m) / np.diff(profile.distance_m)


def steep_mask(grades, threshold):
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Steep threshold must be finite and nonnegative")
    # Subtracting similar elevations can leave a threshold grade just below equality.
    return (abs(grades) >= threshold) | np.isclose(abs(grades), threshold, rtol=1e-12, atol=0)


def run_bounds(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges[::2], edges[1::2]


def longest_run(distance, mask):
    starts, ends = run_bounds(mask)
    return (distance[ends] - distance[starts]).max(initial=0)


def _statistics(distance, elevation, grades, threshold):
    lengths = np.diff(distance)
    rise = np.diff(elevation)
    mean = 100 * (elevation[-1] - elevation[0]) / (distance[-1] - distance[0])
    steep = steep_mask(grades, threshold)
    uphill = steep & (grades > 0)
    downhill = steep & (grades < 0)
    return {
        "start_elevation_m": elevation[0],
        "end_elevation_m": elevation[-1],
        "avg_grade_pct": mean,
        "max_uphill_grade_pct": grades.max(initial=0),
        "max_downhill_grade_pct": (-grades).max(initial=0),
        "avg_abs_grade_pct": np.average(abs(grades), weights=lengths),
        "grade_std_pct": np.sqrt(np.average((grades - mean) ** 2, weights=lengths)),
        "elevation_gain_m": rise.clip(min=0).sum(),
        "elevation_loss_m": (-rise).clip(min=0).sum(),
        "steep_distance_m": lengths[steep].sum(),
        "max_continuous_steep_distance_m": longest_run(distance, steep),
        "steep_uphill_distance_m": lengths[uphill].sum(),
        "steep_downhill_distance_m": lengths[downhill].sum(),
        "max_continuous_steep_uphill_m": longest_run(distance, uphill),
        "max_continuous_steep_downhill_m": longest_run(distance, downhill),
    }


def segment_boundaries(total, segment_length_m):
    if not np.isfinite(segment_length_m) or segment_length_m <= 0:
        raise ValueError("Segment length must be finite and positive")
    starts = np.arange(0, total, segment_length_m)
    return np.append(starts[starts < total], total)


def segment_features(
    profile: RoadProfile, segment_length_m: float = 50, steep_threshold_pct: float = 8
) -> list[dict[str, float | int]]:
    """Split at exact boundaries, retaining each original interval's grade."""
    x = profile.distance_m
    boundaries = segment_boundaries(x[-1], segment_length_m)
    distance = np.union1d(x, boundaries)
    elevation = np.interp(distance, x, profile.elevation_m)
    grades = interval_grades(profile)[np.searchsorted(x, distance[:-1], side="right") - 1]
    indices = np.searchsorted(distance, boundaries)
    return [
        {
            "segment_id": i,
            "start_distance_m": distance[a],
            "end_distance_m": distance[b],
            "length_m": distance[b] - distance[a],
            **_statistics(
                distance[a : b + 1], elevation[a : b + 1], grades[a:b], steep_threshold_pct
            ),
        }
        for i, (a, b) in enumerate(zip(indices[:-1], indices[1:]))
    ]


def _window_extrema(x, z, width):
    if x[-1] < width:
        return np.nan, np.nan
    # Window rise is linear until either edge crosses a sample.
    starts = np.union1d(x[x <= x[-1] - width], x[x >= width] - width)
    grades = 100 * (np.interp(starts + width, x, z) - np.interp(starts, x, z)) / width
    return grades.max(initial=0), (-grades).max(initial=0)


def route_features(
    profile: RoadProfile, steep_threshold_pct: float = 8, flat_tolerance_pct: float = 1e-9
) -> dict[str, float]:
    """Window extrema are NaN for incomplete windows. Flat tolerance is in percentage points."""
    if not np.isfinite(flat_tolerance_pct) or flat_tolerance_pct < 0:
        raise ValueError("Flat tolerance must be finite and nonnegative")
    x, z = profile.distance_m, profile.elevation_m
    lengths = np.diff(x)
    grades = interval_grades(profile)
    stats = _statistics(x, z, grades, steep_threshold_pct)
    stats.update(
        total_distance_m=x[-1],
        min_elevation_m=z.min(),
        max_elevation_m=z.max(),
        elevation_range_m=np.ptp(z),
        net_elevation_change_m=z[-1] - z[0],
        uphill_distance_m=lengths[grades > flat_tolerance_pct].sum(),
        downhill_distance_m=lengths[grades < -flat_tolerance_pct].sum(),
        flat_distance_m=lengths[abs(grades) <= flat_tolerance_pct].sum(),
        steep_distance_ratio=stats["steep_distance_m"] / x[-1],
    )
    for width in (10, 30, 50):
        up, down = _window_extrema(x, z, width)
        stats[f"max_uphill_grade_{width}m_pct"] = up
        stats[f"max_downhill_grade_{width}m_pct"] = down
    return stats
