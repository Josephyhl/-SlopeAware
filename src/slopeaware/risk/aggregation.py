import numpy as np
import pandas as pd

from .constraints import CATEGORIES, PHYSICAL, ROAD, State


def count_states(codes):
    return np.stack([(codes == state).sum(axis=0) for state in State])


def aggregate(edges, states, stops, margin, utilization):
    """Reduce aligned trial × interval arrays. Return trial rows and spatial counts."""
    edges = np.asarray(edges, float)
    length = np.diff(edges)
    if (
        not np.isfinite(edges).all()
        or edges[0] != 0
        or not len(length)
        or (length <= 0).any()
        or margin.shape[1] != len(length)
    ):
        raise ValueError("Expected a continuous, increasing route from zero")
    hits = np.zeros_like(margin, bool)
    unknown = hits.copy()
    needed = hits.copy()
    counts = {}
    records = {}
    for key in CATEGORIES:
        codes = states[key] if key != "hill_start" else stops
        if key == "hill_start" and codes is None:
            codes = np.full((len(margin), 1), State.UNKNOWN)
        bad = codes == State.EXCEEDED
        missing = codes == State.UNKNOWN
        applicable = codes != State.NOT_APPLICABLE
        records[key + "_exceeded"] = bad.any(axis=1)
        records[key + "_unknown"] = missing.any(axis=1)
        records[key + "_applicable"] = applicable.any(axis=1)
        if key in PHYSICAL:
            records[key + "_unknown_count"] = missing.sum(axis=1)
        if key in ROAD:
            hits |= bad
            unknown |= missing
            needed |= applicable
            records[key + "_exceeded_distance_m"] = (bad * length).sum(axis=1)
            counts[key] = count_states(codes)
        elif key == "hill_start":
            counts[key] = count_states(codes) if stops is not None else np.zeros((4, 0), int)
    counts["interval"] = count_states(
        np.where(unknown, State.UNKNOWN, np.where(needed, hits, State.NOT_APPLICABLE))
    )
    confirmed = np.logical_or.reduce([records[k + "_exceeded"] for k in PHYSICAL])
    incomplete = np.logical_or.reduce([records[k + "_unknown"] for k in PHYSICAL])
    distance = np.minimum(edges[-1], (hits * length).sum(axis=1))
    starts = np.maximum.accumulate(np.where(hits, 0.0, edges[1:]), axis=1)
    runs = edges[1:] - starts
    longest = runs.argmax(axis=1)
    idx = np.arange(len(margin))
    peak = np.where(np.isnan(utilization), -np.inf, utilization).argmax(axis=1)
    maximum = utilization[idx, peak]
    first = np.where(hits.any(axis=1), edges[hits.argmax(axis=1)], np.nan)
    if stops is not None and stops.shape[1]:
        events = np.where(stops == State.EXCEEDED, states["stop_locations"], np.inf).min(axis=1)
        first = np.fmin(first, np.where(np.isfinite(events), events, np.nan))
    records.update(
        route_exceeded=confirmed,
        route_unknown=incomplete,
        route_applicable=needed.any(axis=1) | records["hill_start_applicable"],
        outcome=np.select(
            [confirmed & incomplete, confirmed, incomplete],
            ["partial_exceedance", "full_exceedance", "unresolved"],
            default="full_non_exceedance",
        ),
        unknown_distance_m=(unknown * length).sum(axis=1),
        any_exceeded_distance_m=distance,
        exceeded_distance_ratio=distance / edges[-1],
        max_continuous_exceeded_distance_m=runs[idx, longest],
        longest_start_m=np.where(distance > 0, starts[idx, longest], np.nan),
        longest_end_m=np.where(distance > 0, edges[longest + 1], np.nan),
        first_exceedance_distance_m=first,
        maximum_constraint_utilization=maximum,
        limiting_interval_start_m=np.where(np.isnan(maximum), np.nan, edges[peak]),
        limiting_interval_end_m=np.where(np.isnan(maximum), np.nan, edges[peak + 1]),
        min_traction_margin=np.min(margin, axis=1),
        max_combined_utilization=np.max(utilization, axis=1),
    )
    return pd.DataFrame(records), counts
