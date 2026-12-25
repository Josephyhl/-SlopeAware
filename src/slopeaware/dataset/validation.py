import json
from pathlib import Path

import numpy as np
import pandas as pd

from .checkpoint import atomic, clean, read
from .configuration import digest, fingerprint, load_config
from .features import SPATIAL, model_inputs, schema
from .generation import RATES, TARGETS, quality
from .sampling import make_plan
from .schema import CATEGORIES
from .splitting import check_isolation

PRIMARY = "route_exceedance_rate"


def tables(folder):
    return {
        key: pd.read_csv(Path(folder) / (key + ".csv"), index_col="scenario_id")
        for key in ("features", "targets", "metadata", "diagnostics", "splits", "scenario_manifest")
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_rates(y, d, n):
    for key, label in RATES.items():

        def field(name):
            return d[key + "_" + name]

        known = field("evaluable_sample_count")
        hits = field("exceeded_sample_count")
        missing = field("unknown_sample_count")
        applicable = field("applicable_sample_count")
        counts = pd.concat(
            [known, hits, missing, applicable, field("not_applicable_sample_count")], axis=1
        )
        require(
            (counts.ge(0) & counts.mod(1).eq(0)).all().all() and field("sample_count").eq(n).all(),
            "Invalid sample count",
        )
        require(
            (
                (known >= hits)
                & (hits >= 0)
                & (missing >= 0)
                & (known + missing == applicable)
                & (applicable + field("not_applicable_sample_count") == n)
                & (applicable <= n)
            ).all(),
            f"Invalid denominator for {key}",
        )
        require(
            np.allclose(y[label], hits / known, equal_nan=True, rtol=1e-12), "Invalid target " + key
        )
        require(
            np.allclose(field("coverage_ratio"), known / applicable, equal_nan=True),
            "Invalid coverage",
        )
        require(y[label].dropna().between(0, 1).all(), "Invalid rate")
        require(
            np.allclose(
                field("mc_standard_error"),
                np.sqrt(y[label] * (1 - y[label]) / known),
                equal_nan=True,
            ),
            "Invalid Monte Carlo precision",
        )
        require(
            np.allclose(
                field("upper_bound"),
                (hits + missing) / applicable,
                equal_nan=True,
                atol=1e-9,
            ),
            "Inconsistent missing-information bounds",
        )
        require(
            (field("lower_bound").fillna(0) * applicable >= hits - 1e-8).all(),
            "Missing known exceedance",
        )
        for low, high in (("wilson_low", "wilson_high"), ("lower_bound", "upper_bound")):
            a, b = field(low), field(high)
            valid = known > 0 if low == "wilson_low" else applicable > 0
            require(
                (a.notna() == valid).all()
                and (b.notna() == valid).all()
                and ((a[valid] >= 0) & (a[valid] <= b[valid]) & (b[valid] <= 1)).all(),
                "Invalid bounds",
            )
            if low == "wilson_low":
                require(
                    (
                        (a[valid] <= y.loc[valid, label] + 1e-12)
                        & (y.loc[valid, label] <= b[valid] + 1e-12)
                    ).all(),
                    "Wilson interval excludes rate",
                )
    require(
        np.allclose(d.route_lower_bound, d.lower_bound)
        and np.allclose(d.route_upper_bound, d.upper_bound)
        and np.allclose(d.lower_bound, d.confirmed_exceedance_count / n)
        and np.allclose(d.upper_bound, (d.confirmed_exceedance_count + d.unresolved_count) / n),
        "Identification bounds",
    )


def distribution(y):
    stats = y.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
    counts = {
        "zero": int((y == 0).sum()),
        "one": int((y == 1).sum()),
        "unknown": int(y.isna().sum()),
    }
    bins = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    for a, b in zip(bins, bins[1:]):
        counts[f"{a:g}-{b:g}"] = int(((y > 0) & (y >= a) & (y < b)).sum())
    return dict(statistics=stats, bins=counts)


def report(x, y, m, training_only=False):
    numeric = x.drop(columns=list(CATEGORIES))
    corr = numeric.corr()
    high = []
    duplicates = []
    for i, a in enumerate(x):
        for b in x.columns[:i]:
            if x[a].equals(x[b]):
                duplicates.append([a, b])
            if a in corr and b in corr and abs(corr.at[a, b]) >= 0.95:
                high.append([a, b, corr.at[a, b]])
    train = (m.split == "train") & (m.quality == "eligible")
    masks = {
        "all": m.index.notna(),
        "eligible_train": train,
        "validation": m.split == "validation",
        "test": m.split == "test",
        "stress": m.design == "stress",
    }
    if training_only:
        masks = {"train": m.split == "train", "eligible_train": train}
    groups = (
        "split",
        "design",
        "road_id",
        "geometry_family",
        "elevation_family",
        "material",
        "weather_family",
        "surface_condition",
        "vehicle_type",
        "tire_type",
        "drivetrain",
    )
    eligibility = {key: pd.crosstab(m[key], m.quality).to_dict(orient="index") for key in groups}
    return dict(
        planned=len(m),
        roads=m.road_id.nunique(),
        eligible_training=int(train.sum()),
        quality=m.quality.value_counts()
        .reindex(["eligible", "partial", "unresolved", "failed"], fill_value=0)
        .to_dict(),
        eligibility=eligibility,
        unsupported=int(m.unsupported.eq(True).sum()),
        invalid_rows=0,
        duplicate_scenarios=int(m.physical_hash.dropna().duplicated().sum()),
        split_sizes=m.split.value_counts().to_dict(),
        split_roads=m.groupby("split").road_id.nunique().to_dict(),
        rejection_count=int(m.drop_duplicates("road_id").rejection_count.sum()),
        overlap_count=0,
        features=len(x.columns),
        categorical=len(CATEGORIES),
        numerical=len(numeric.columns),
        constant=x.columns[x.nunique() <= 1].tolist(),
        near_constant=[
            k
            for k in x
            if x[k].nunique() > 1 and x[k].value_counts(normalize=True, dropna=False).max() >= 0.99
        ],
        missing_pct=(x.isna().mean() * 100).to_dict(),
        duplicate_features=duplicates,
        highly_correlated=high,
        distributions={k: distribution(y.loc[mask, PRIMARY]) for k, mask in masks.items()},
    )


def validate_contacts(d, cfg):
    policy = cfg.get("contact", {}).get("mixed_surface_policy", "strict")
    require(d.mixed_surface_policy.eq(policy).all(), "Changed contact policy")
    for row in d.itertuples():
        groups = json.loads(row.contact_scenarios)
        count = supported = 0
        for group in groups:
            if not group:
                continue
            weights = np.array([c["weight"] for c in group])
            require(
                len(group) >= 2
                and (weights > 0).all()
                and np.isclose(weights.sum(), 1, rtol=0, atol=1e-12),
                "Invalid contact weights",
            )
            for c in group:
                values = [c["mu_" + k] for k in ("traction", "braking", "lateral")]
                require(
                    all(v is None or (np.isfinite(v) and v >= 0) for v in values),
                    "Invalid candidate coefficient",
                )
                count += 1
                supported += int(None not in values)
        require(
            row.mixed_surface_detected == bool(count)
            and count == row.candidate_surface_count
            and supported == row.supported_candidate_count
            and count - supported == row.unsupported_candidate_count,
            "Invalid candidate counts",
        )
    require(
        d.mixed_surface_coverage_ratio.notna().equals(d.mixed_surface_detected.astype(bool))
        and d.mixed_surface_coverage_ratio.dropna().between(0, 1 + 1e-12).all(),
        "Invalid support",
    )


def validate(folder):
    folder = Path(folder)
    cfg = load_config(folder / "config.json")
    manifest = read(folder / "manifest.json")
    require(
        manifest["fingerprint"] == fingerprint(cfg)
        and read(folder / "feature_schema.json") == schema(cfg),
        "Schema or configuration mismatch",
    )
    plan, _ = make_plan(cfg)
    require(
        digest(plan) == manifest["plan_hash"]
        and pd.DataFrame(plan).to_csv(index=False)
        == (folder / "scenario_manifest.csv").read_text(),
        "Nonreproducible manifest",
    )
    data = tables(folder)
    m = data["metadata"]
    for name, frame in data.items():
        require(
            frame.index.is_unique and frame.index.equals(data["scenario_manifest"].index),
            f"Inconsistent identifiers in {name}",
        )
    require(m[data["scenario_manifest"].columns].equals(data["scenario_manifest"]), "Changed plan")
    require(m[data["splits"].columns].equals(data["splits"]), "Changed splits")
    require(
        m.road_id.nunique() == m.geometry_hash.nunique() == cfg["roads"]
        and (m.groupby("road_id").size() == cfg["per_road"]).all(),
        "Invalid road grouping",
    )
    require(
        m.quality.isin(["eligible", "partial", "unresolved", "failed"]).all(), "Invalid quality"
    )
    require(
        m.loc[m.quality != "failed", ["weather_hash", "physical_hash"]].notna().all().all(),
        "Missing fingerprints",
    )
    check_isolation(m)
    ok = m.quality != "failed"
    failed = pd.read_csv(folder / "failed_scenarios.csv")
    require(failed.scenario_id.tolist() == m.index[~ok].tolist(), "Invalid failure inventory")
    x = model_inputs(data["features"])
    if cfg.get("feature_version") == "7C":
        s = data["features"].loc[ok, list(SPATIAL)]
        lengths = s.filter(like="_distance_m")
        require(
            s.drop(columns=s.filter(like="curvature").columns).dropna().ge(0).all().all()
            and lengths.le(m.loc[ok, "length_m"].to_numpy()[:, None] + 1e-6).all().all(),
            "Invalid spatial surface feature",
        )
    y = data["targets"]
    d = data["diagnostics"].loc[ok]
    require(tuple(y.columns) == TARGETS and y.loc[~ok].isna().all().all(), "Target schema mismatch")
    for key in (*CATEGORIES, "speed_kmh"):
        require((x.loc[ok, key] == m.loc[ok, key]).all(), f"Invalid category or speed {key}")
    numeric = x.drop(columns=list(CATEGORIES))
    require(not np.isinf(numeric.to_numpy(float)).any(), "Infinite input")
    require(not np.isinf(y.to_numpy(float)).any(), "Nonfinite target statistic")
    require(x.loc[ok, "speed_kmh"].gt(0).all(), "Invalid operating speed")
    for key in ("max_uphill_grade_pct", "max_downhill_grade_pct"):
        require(
            x.loc[ok, key].between(0, cfg["grade_magnitude_pct"][1] + 1e-7).all(), "Invalid grade"
        )
    for key in ("ground_clearance_mm", "vehicle_mass_kg", "min_turn_radius_m", "avg_road_width_m"):
        require(x[key].dropna().gt(0).all(), "Invalid dimension " + key)
    for key in (
        "estimated_snow_depth_cm",
        "estimated_ice_thickness_mm",
        "estimated_water_mm",
        "total_snowfall_cm",
        "total_rainfall_mm",
        "total_freezing_rain_mm",
        "stop_sign_count",
    ):
        require(x[key].dropna().ge(0).all(), "Invalid quantity " + key)
    require(x.loc[ok, "is_straight"].isin([0, 1]).all(), "Invalid flag")
    require(
        np.allclose(
            x.loc[ok, ["paved_ratio", "unpaved_ratio", "unknown_surface_ratio"]].sum(axis=1), 1
        ),
        "Material shares do not reconcile",
    )
    require(x.loc[~ok].isna().all().all(), "Failed rows must be blank")

    require(
        (x.loc[ok, "total_distance_m"] > 0).all()
        and np.allclose(x.loc[ok, "total_distance_m"], m.loc[ok, "length_m"]),
        "Invalid length",
    )
    for k in x:
        if k.endswith("_ratio"):
            require(x[k].dropna().between(-1e-12, 1 + 1e-12).all(), "Invalid fraction " + k)
    require(
        x.loc[ok, "min_turn_radius_m"].isna().equals(x.loc[ok, "is_straight"].eq(1)),
        "Invalid radius",
    )
    require(y.expected_exceeded_distance_ratio.dropna().between(0, 1).all(), "Bad exposure")
    for k in ("expected_exceeded_distance_m", "expected_max_continuous_exceeded_distance_m"):
        require(
            (y[k].dropna() >= 0).all() and not (y[k] > m.length_m + 1e-8).any(), "Invalid distance"
        )
    if ok.any():
        validate_rates(y.loc[ok], d, cfg["samples"])
        expected = [
            quality(v, n, r, cfg)
            for v, n, r in zip(
                y.loc[ok, PRIMARY],
                d.route_evaluable_sample_count,
                d.route_coverage_ratio,
                strict=True,
            )
        ]
        require(expected == m.quality[ok].tolist(), "Incorrect eligibility")
    v2 = "training_design" in cfg
    if v2:
        require(not m.loc[m.split != "train", "design"].eq("boundary").any(), "Held-out boundary")
        require(not m.physical_hash.dropna().duplicated().any(), "Duplicate scenarios")
        require(not m.weather_hash.dropna().duplicated().any(), "Duplicate histories")
        require(m.simulation_seed.is_unique, "Duplicate trial streams")
        if ok.any():
            validate_contacts(d, cfg)
    summary = clean(report(x, y, m, training_only=v2))
    atomic(folder / "quality_report.json", summary)
    return summary
