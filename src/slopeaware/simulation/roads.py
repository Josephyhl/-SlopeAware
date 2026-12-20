from collections.abc import Sequence

import numpy as np

from slopeaware.terrain.profile import RoadProfile

ROAD_TYPES = (
    "flat",
    "constant_uphill",
    "constant_downhill",
    "rolling_hills",
    "short_steep_climb",
    "sustained_steep_climb",
    "mixed_mountain_road",
)


def generate_road(
    road_type: str,
    *,
    road_length_m: float = 1000,
    sampling_interval_m: float = 10,
    initial_elevation_m: float = 300,
    random_seed: int = 42,
    minimum_grade_pct: float = -20,
    maximum_grade_pct: float = 20,
    grade_pct: float | None = None,
    segment_length_m: float | None = None,
    segments: Sequence[tuple[float, float]] | None = None,
) -> RoadProfile:
    """Use positive preset grades or signed (length_m, grade_pct) pairs for custom."""
    if not np.isfinite(
        [
            road_length_m,
            sampling_interval_m,
            initial_elevation_m,
            minimum_grade_pct,
            maximum_grade_pct,
        ]
    ).all():
        raise ValueError("Road parameters must be finite")
    if min(road_length_m, sampling_interval_m) <= 0 or minimum_grade_pct > maximum_grade_pct:
        raise ValueError("Invalid road length, sampling interval or grade bounds")
    if road_type not in (*ROAD_TYPES, "custom"):
        raise ValueError(f"Unknown road type: {road_type}")
    if (segments is not None) != (road_type == "custom"):
        raise ValueError("Specify segments only for a custom road")
    if grade_pct is not None and (
        road_type in ("flat", "mixed_mountain_road", "custom")
        or not np.isfinite(grade_pct)
        or grade_pct <= 0
    ):
        raise ValueError("Expected a positive grade magnitude for a sloped preset")
    if segment_length_m is not None and (
        road_type not in ("rolling_hills", "short_steep_climb", "sustained_steep_climb")
        or not 0 < segment_length_m <= road_length_m
    ):
        raise ValueError("Expected a hill or climb length within the road")

    distance = np.arange(0, road_length_m, sampling_interval_m, dtype=float)
    distance = np.append(distance[distance < road_length_m], road_length_m)
    if road_type == "mixed_mountain_road":
        rng = np.random.default_rng(random_seed)
        # Interpolate random targets about 100 m apart, even for irregular final intervals.
        anchors = np.linspace(0, road_length_m, max(2, int(np.ceil(road_length_m / 100)) + 1))
        targets = rng.uniform(minimum_grade_pct, maximum_grade_pct, anchors.size)
        grades = np.interp(distance[:-1] + np.diff(distance) / 2, anchors, targets)
    else:
        if segments is not None:
            pairs = np.asarray(segments, dtype=float)
            if (
                pairs.ndim != 2
                or pairs.shape[1] != 2
                or not pairs.size
                or not np.isfinite(pairs).all()
            ):
                raise ValueError("Expected finite length and grade pairs")
            lengths, levels = pairs.T
            ends = np.cumsum(lengths)
            if np.any(lengths <= 0) or not np.isclose(ends[-1], road_length_m, rtol=1e-13, atol=0):
                raise ValueError("Positive segment lengths must span the road")
            breaks = ends[:-1]
        elif road_type == "rolling_hills":
            span = segment_length_m or road_length_m / 8
            breaks = np.arange(0, road_length_m, span)[1:]
            breaks = breaks[breaks < road_length_m]
            levels = (grade_pct or 6) * (-1) ** np.arange(len(breaks) + 1)
        elif road_type.endswith("_climb"):
            fraction = 0.1 if road_type == "short_steep_climb" else 0.5
            start = (road_length_m - (segment_length_m or fraction * road_length_m)) / 2
            breaks = [start, road_length_m - start]
            levels = np.array([0, grade_pct or 15, 0])
        else:
            direction = {"flat": 0, "constant_uphill": 1, "constant_downhill": -1}[road_type]
            breaks = []
            levels = np.array([direction * (grade_pct or 5)])
        # Prefer exact transitions over nearly coincident decimal grid points.
        breaks = np.asarray(breaks)
        indices = np.searchsorted(distance, breaks)
        for offset in (-1, 0):
            nearby = np.clip(indices + offset, 0, len(distance) - 1)
            match = np.isclose(distance[nearby], breaks, rtol=1e-14, atol=0)
            interior = (nearby > 0) & (nearby < len(distance) - 1)
            distance[nearby[match & interior]] = breaks[match & interior]
        distance = np.union1d(distance, breaks)
        grades = levels[np.searchsorted(breaks, distance[:-1], side="right")]
        if np.any((grades < minimum_grade_pct) | (grades > maximum_grade_pct)):
            raise ValueError("Requested grades exceed the configured bounds")

    changes = np.diff(distance) * grades / 100
    return RoadProfile(distance, initial_elevation_m + np.r_[0, np.cumsum(changes)])
