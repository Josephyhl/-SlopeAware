from math import nan, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from .constraints import CATEGORIES, PHYSICAL, ROAD

Z = NormalDist().inv_cdf(0.975)


def precision(exceeded, evaluable, total, unknown=0):
    if not 0 <= exceeded <= evaluable <= total - unknown or total <= 0 or unknown < 0:
        raise ValueError("Inconsistent trial counts")
    rate = se = low = high = nan
    if evaluable:
        n = evaluable
        rate = exceeded / n
        se = sqrt(rate * (1 - rate) / n)
        center = (exceeded + Z**2 / 2) / (n + Z**2)
        radius = Z * sqrt(n * rate * (1 - rate) + Z**2 / 4) / (n + Z**2)
        low = 0.0 if exceeded == 0 else center - radius
        high = 1.0 if exceeded == n else center + radius
    return dict(
        rate=rate,
        sample_count=total,
        evaluable_sample_count=evaluable,
        exceeded_sample_count=exceeded,
        unknown_sample_count=unknown,
        not_applicable_sample_count=total - evaluable - unknown,
        not_applicable=not (evaluable + unknown),
        coverage_ratio=evaluable / (evaluable + unknown) if evaluable + unknown else nan,
        mc_standard_error=se,
        wilson_low=low,
        wilson_high=high,
        wilson_width=high - low,
    )


def targets(trials):
    n = len(trials)
    result = {}
    summaries = []
    for key in (*CATEGORIES, "route"):
        known = trials[key + "_applicable"] & ~trials[key + "_unknown"]
        hit = trials[key + "_exceeded"]
        stats = precision(
            int((hit & known).sum()), int(known.sum()), n, int(trials[key + "_unknown"].sum())
        )
        summaries.append(dict(category=key, **stats))
        prefix = {"clearance": "clearance_exposure", "no_finite_stop": "no_finite_stop"}.get(
            key, key + "_exceedance"
        )
        result[prefix + "_rate"] = stats["rate"]
        result.update({key + "_" + k: v for k, v in stats.items() if k != "rate"})
    confirmed = int(trials.route_exceeded.sum())
    unresolved = int((trials.outcome == "unresolved").sum())
    result.update(
        full_non_exceedance_count=int((trials.outcome == "full_non_exceedance").sum()),
        confirmed_exceedance_count=confirmed,
        unresolved_count=unresolved,
        partial_exceedance_count=int((trials.outcome == "partial_exceedance").sum()),
        lower_bound=confirmed / n,
        upper_bound=(confirmed + unresolved) / n,
    )
    resolved = precision(confirmed, n - unresolved, n, unresolved)
    result.update({"confirmed_case_" + k: v for k, v in resolved.items()})
    for field, quantile in (("min_traction_margin", 0.05), ("max_combined_utilization", 0.95)):
        values = trials[field].to_numpy()
        finite = values[np.isfinite(values)]
        result["expected_" + field] = finite.mean() if finite.size else nan
        result["median_" + field] = np.median(finite) if finite.size else nan
        result[f"p{round(100 * quantile):02d}_" + field] = (
            np.quantile(finite, quantile) if finite.size else nan
        )
        result[field + "_finite_coverage"] = finite.size / n
        result[field + "_infinite_fraction"] = np.isinf(values).mean()
    spatial = trials[trials.unknown_distance_m == 0]
    result["distance_coverage_ratio"] = len(spatial) / n
    for field in (
        "any_exceeded_distance_m",
        "exceeded_distance_ratio",
        "max_continuous_exceeded_distance_m",
    ):
        result["expected_" + field.removeprefix("any_")] = spatial[field].mean()
    rates = {
        k: result[k + "_exceedance_rate"]
        for k in PHYSICAL
        if np.isfinite(result[k + "_exceedance_rate"])
    }
    result["dominant_constraint"] = (
        max(rates, key=rates.get) if rates and max(rates.values()) > 0 else None
    )
    return result, pd.DataFrame(summaries)


def spatial_targets(edges, locations, counts, frequency=0.5):
    if not 0 <= frequency <= 1:
        raise ValueError("Invalid reporting frequency")
    frames = []
    for key in ("interval", *ROAD, "hill_start"):
        prefix = (
            "interval_" + key if key in ROAD else ("stop" if key == "hill_start" else "interval")
        )
        rows = [
            precision(int(hit), int(ok + hit), int(na + unknown + ok + hit), int(unknown))
            for na, unknown, ok, hit in counts[key].T
        ]
        frame = pd.DataFrame(rows, columns=precision(0, 0, 1)).rename(
            columns={"rate": "exceedance_rate"}
        )
        frames.append(frame.add_prefix(prefix + "_"))
    stops = frames.pop()
    stops["distance_m"] = locations if locations is not None else []
    segments = pd.concat(frames, axis=1)
    segments["start_distance_m"] = edges[:-1]
    segments["end_distance_m"] = edges[1:]
    critical = dict(frequency_threshold=frequency, stop_inventory_known=locations is not None)
    for label, frame, column in (
        ("interval", segments, "start_distance_m"),
        ("stop", stops, "distance_m"),
    ):
        rate = frame[label + "_exceedance_rate"]
        critical["most_exceeded_" + label + "_m"] = (
            frame.loc[rate.idxmax(), column] if rate.max() > 0 else nan
        )
    frequent = segments[segments.interval_exceedance_rate >= frequency]
    critical["first_frequent_interval_m"] = (
        frequent.start_distance_m.iloc[0] if len(frequent) else nan
    )
    return segments, stops, critical
