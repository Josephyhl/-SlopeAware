"""Dataset audit and training-only descriptive statistics."""

from pathlib import Path

import numpy as np
import pandas as pd

from .checkpoint import atomic, read
from .configuration import FAMILIES
from .features import SCHEMA, UNAVAILABLE, pilot_inputs
from .schema import INDICATORS
from .validation import PRIMARY, distribution, report, tables

QUALITY = ["eligible", "partial", "unresolved", "failed"]
FACTORS = [
    "surface_condition",
    "material",
    "tire_type",
    "traction_device",
    "weather_family",
    "maintenance",
    "design",
]


def saturation(y, quality):
    selected = y[quality == "eligible"]
    hist = distribution(selected)
    freq = np.array(list(hist["bins"].values()))
    prob = freq[freq > 0] / max(len(selected), 1)
    return dict(
        n=len(y),
        quality=quality.value_counts().reindex(QUALITY, fill_value=0).to_dict(),
        eligible_pct=100 * (quality == "eligible").mean(),
        unresolved_pct=100 * (quality == "unresolved").mean(),
        eligible_bins=hist["bins"],
        all_bins=distribution(y)["bins"],
        zero_pct=100 * selected.eq(0).mean(),
        one_pct=100 * selected.eq(1).mean(),
        intermediate_pct=100 * selected.between(0, 1, inclusive="neither").mean(),
        central_pct=100 * selected.between(0.1, 0.9).mean(),
        central_count=selected.between(0.1, 0.9).sum(),
        endpoint_pct=100 * selected.isin([0, 1]).mean(),
        mean=selected.mean(),
        median=selected.median(),
        std=selected.std(),
        iqr=selected.quantile(0.75) - selected.quantile(0.25),
        entropy_bits=-np.dot(prob, np.log2(prob)) if len(selected) else None,
    )


def counts(m):
    return {k: m[k].value_counts(dropna=False).to_dict() for k in FACTORS}


def audit(data):
    m = data["metadata"]
    d = data["diagnostics"]
    y = data["targets"][PRIMARY]
    q = pd.Series(
        np.select(
            [
                m.quality.eq("failed"),
                ~np.isfinite(y),
                (d.route_evaluable_sample_count < 1800) | (d.route_coverage_ratio < 0.9),
            ],
            ["failed", "unresolved", "partial"],
            default="eligible",
        ),
        index=m.index,
    )
    if not q.equals(m.quality):
        raise ValueError("Eligibility mismatch")
    unresolved = m.loc[q == "unresolved"]
    mixed = unresolved[unresolved.surface_condition.str.contains("mixed", na=False)]
    return dict(
        planned=len(data["scenario_manifest"]),
        quality=q.value_counts().to_dict(),
        splits=pd.crosstab(m.split, q).to_dict("index"),
        mixed_unresolved=len(mixed),
        mixed_incomplete_registry=mixed.unsupported_reason.str.contains(
            "unsupported|out-of-domain"
        ).sum(),
        coverage=counts(m),
        unresolved=counts(unresolved),
        missing=data["features"].isna().sum().to_dict(),
        distribution=distribution(y),
    )


def feature_review(x, m, y):
    stats = report(x, y, m, training_only=True)
    matrix = pilot_inputs(x)
    expected = {
        "vehicle_type": "vehicle",
        "drivetrain": "drive",
        "tire_type": "tire",
        "traction_device": "device",
        "transmission": "transmission",
    }
    unexpected = {k: sorted(set(x[k].dropna()) - set(FAMILIES[v])) for k, v in expected.items()}
    return dict(
        default_columns=list(matrix),
        raw_columns=len(x.columns),
        excluded={
            **{k: "optional measurement unavailable" for k in UNAVAILABLE},
            "is_straight": "complement of has_curve",
        },
        indicators={k: dict(group=g, definition=v) for k, (g, v) in INDICATORS.items()},
        raw_groups={k: v["group"] for k, v in SCHEMA.items()},
        missing_types=dict(
            structural=["min_turn_radius_m", "max_uphill_grade_at_stop_pct"],
            unknown_observations=["weather gaps", "unknown plowing history"],
            optional=list(UNAVAILABLE),
            unsupported="friction and label diagnostics only",
            conditional=["avg_hours_since_plowing", "snowfall_since_plowing_cm"],
        ),
        redundancy=[
            "steep_distance_m = steep_uphill_distance_m + steep_downhill_distance_m",
            "steep_curve_distance_m = steep_uphill_curve_distance_m"
            " + steep_downhill_curve_distance_m",
            "paved_ratio + unpaved_ratio + unknown_surface_ratio = 1",
            "min_turn_radius_m = 1 / max_abs_curvature_per_m on curves",
            "avg_grade_pct = 100 * (elevation_gain_m - elevation_loss_m) / total_distance_m",
        ],
        unexpected_categories=unexpected,
        training_missing=x.isna().sum().to_dict(),
        **{
            k: stats[k]
            for k in ("constant", "near_constant", "duplicate_features", "highly_correlated")
        },
    )


def training(data):
    train = data["metadata"].split.eq("train")
    return {k: v.loc[train] for k, v in data.items()}


def describe(data):
    m = data["metadata"]
    y = data["targets"][PRIMARY]
    masks = {"all": m.split.eq("train"), "non_stress": m.design.ne("stress")}
    masks.update({k: m.design.eq(k) for k in m.design.unique()})
    return {k: saturation(y[mask], m.quality[mask]) for k, mask in masks.items()}


def review(folder, data):
    cfg = read(folder / "config.json")
    reference = tables(Path(cfg["reference"]))
    m = data["metadata"]
    overlaps = {
        k: len(set(m[k].dropna()) & set(reference["metadata"][k].dropna()))
        for k in ("parent_id", "geometry_hash", "weather_hash", "physical_hash", "simulation_seed")
    }
    base = training(reference)
    current = training(data)
    train = current["metadata"]
    d = current["diagnostics"]
    mixed = d.mixed_surface_detected.eq(True)
    atomic(
        folder / "feature_eligibility.json",
        feature_review(current["features"], train, current["targets"]),
    )
    atomic(
        folder / "sampling_report.json",
        dict(
            reference_audit=audit(reference),
            reference_training=describe(base),
            reference_features=feature_review(base["features"], base["metadata"], base["targets"]),
            training=describe(current),
            training_coverage=counts(train),
            reference_overlap=overlaps,
            split_design=pd.crosstab(m.split, m.design).to_dict("index"),
        ),
    )
    atomic(
        folder / "mixed_surface_report.json",
        dict(
            contact=cfg["contact"],
            training_detected=mixed.sum(),
            training_quality=train.quality[mixed].value_counts().to_dict(),
            training_incomplete_support=d.unsupported_candidate_count[mixed].gt(0).sum(),
            training_support=d.mixed_surface_coverage_ratio[mixed].describe().to_dict(),
            training_unresolved=counts(train[train.quality == "unresolved"]),
            training_partial=counts(train[train.quality == "partial"]),
        ),
    )
