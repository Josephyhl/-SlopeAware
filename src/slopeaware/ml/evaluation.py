from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from slopeaware.dataset.configuration import FAMILIES

BINS = ["0", "(0, .10)", "[.10, .25)", "[.25, .50)", "[.50, .75)", "[.75, .90)", "[.90, 1)", "1"]
MIN_GROUP = 5


def regions(y):
    y = np.asarray(y)
    cuts = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    masks = [y == 0, *[(y > 0) & (y >= a) & (y < b) for a, b in zip(cuts, cuts[1:])], y == 1]
    return dict(zip(BINS, masks, strict=True)) | dict(
        intermediate=(y > 0) & (y < 1),
        central=(y >= 0.1) & (y <= 0.9),
        high=y >= 0.75,
        low=y < 0.25,
        moderate=(y >= 0.25) & (y < 0.75),
        near_boundary=((y > 0) & (y < 0.1)) | ((y > 0.9) & (y < 1)),
    )


def metrics(y, pred):
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    if y.ndim != 1 or pred.shape != y.shape or not len(y) or not np.isfinite([y, pred]).all():
        raise ValueError("Invalid prediction vectors")
    error = pred - y
    absolute = abs(error)
    mse = np.mean(error**2)
    result = dict(
        n=len(y),
        mae=absolute.mean(),
        mae_pp=100 * absolute.mean(),
        mse=mse,
        rmse=np.sqrt(mse),
        r2=r2_score(y, pred) if np.ptp(y) > 0 else None,
        median_ae=np.median(absolute),
        max_ae=absolute.max(),
        p90_ae=np.quantile(absolute, 0.90),
        p95_ae=np.quantile(absolute, 0.95),
        signed_error=error.mean(),
        below_zero_pct=100 * (pred < 0).mean(),
        above_one_pct=100 * (pred > 1).mean(),
        max_negative_deviation=max(0.0, -pred.min()),
        max_positive_deviation=max(0.0, pred.max() - 1),
    )
    masks = regions(y)
    for k in ("intermediate", "central", "high"):
        mask = masks[k]
        result[k + "_n"] = int(mask.sum())
        result[k + "_mae"] = absolute[mask].mean() if mask.sum() >= MIN_GROUP else None
    high = masks["high"]
    result["high_underestimation"] = (
        np.maximum(-error[high], 0).mean() if high.sum() >= MIN_GROUP else None
    )
    return result


def road_metrics(y, pred, parents):
    e = np.asarray(pred) - np.asarray(y)
    frame = pd.DataFrame(dict(parent_id=np.asarray(parents), absolute=abs(e), squared=e**2))
    road = frame.groupby("parent_id").agg(
        n=("absolute", "size"), mae=("absolute", "mean"), mse=("squared", "mean")
    )
    road["rmse"] = np.sqrt(road.mse)
    return road.sort_values("mae", ascending=False).reset_index()


def grouped_bootstrap(errors, parents, repeats, seed):
    """Paired resampling with replacement. Each repeated road adds its full row count."""
    grouped = errors.groupby(np.asarray(parents))
    sums = grouped.sum().to_numpy()
    n = grouped.size().to_numpy()
    draws = np.random.default_rng(seed).integers(0, len(n), size=(repeats, len(n)))
    means = sums[draws].sum(axis=1) / n[draws].sum(axis=1)[:, None]
    rows = []
    for i, j in [(i, None) for i in range(len(errors.columns))] + list(
        combinations(range(len(errors.columns)), 2)
    ):
        diff = means[:, i] if j is None else means[:, i] - means[:, j]
        point = errors.iloc[:, i].mean() - (0 if j is None else errors.iloc[:, j].mean())
        rows.append(
            dict(
                model=errors.columns[i],
                minus="" if j is None else errors.columns[j],
                estimate=point,
                lower=np.quantile(diff, 0.025),
                upper=np.quantile(diff, 0.975),
                replicates=repeats,
                roads=len(n),
            )
        )
    return pd.DataFrame(rows)


def subgroups(sample, pred):
    m = sample.meta
    x = sample.x
    grade = x[["max_uphill_grade_pct", "max_downhill_grade_pct"]].max(axis=1)
    columns = {
        k: m[k]
        for k in (
            "vehicle_type",
            "drivetrain",
            "tire_type",
            "traction_device",
            "speed_kmh",
            "material",
            "weather_family",
            "mixed_surface_detected",
            "maintenance",
        )
    }
    columns["grade_pct"] = pd.cut(grade, [0, 5, 10, 15, np.inf], right=False)
    columns["snow_cm"] = pd.cut(x.estimated_snow_depth_cm, [0, 1, 5, 10, 20, np.inf], right=False)
    families = dict(
        vehicle_type="vehicle",
        drivetrain="drive",
        tire_type="tire",
        traction_device="device",
        speed_kmh="speed",
        material="material",
        weather_family="weather",
        maintenance="maintenance",
    )
    groups = {"target": regions(sample.y)}
    for col, values in columns.items():
        labels = values.astype("str").fillna("unknown")
        levels = (
            list(map(str, values.cat.categories))
            if isinstance(values.dtype, pd.CategoricalDtype)
            else FAMILIES[families[col]]
            if col in families
            else ["False", "True"]
        )
        groups[col] = {
            k: labels.eq(k).to_numpy() for k in dict.fromkeys([*levels, *labels.unique()])
        }
    error = np.asarray(pred) - sample.y.to_numpy()
    rows = []
    for key, items in groups.items():
        for label, mask in items.items():
            e = error[mask]
            n = len(e)
            row = dict(
                group=key,
                level=label,
                n=n,
                weak=n < 30,
                mae=np.nan,
                rmse=np.nan,
                signed_error=np.nan,
            )
            if n >= MIN_GROUP:
                row.update(mae=abs(e).mean(), rmse=np.sqrt((e**2).mean()), signed_error=e.mean())
            rows.append(row)
    return pd.DataFrame(rows)
