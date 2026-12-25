from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import read
from slopeaware.dataset.features import SCHEMA, SPATIAL, pilot_inputs
from slopeaware.dataset.schema import CATEGORIES, INDICATORS
from slopeaware.dataset.splitting import check_isolation
from slopeaware.dataset.validation import PRIMARY
from slopeaware.risk.diagnostics import DEFAULT_FEATURES

GROUPS = (
    {k: v["group"] for k, v in SCHEMA.items()}
    | {k: v[0] for k, v in INDICATORS.items()}
    | dict.fromkeys(SPATIAL, "spatial_surface")
)
COLUMNS = list(pilot_inputs(pd.DataFrame(columns=list(SCHEMA))).columns)


@dataclass
class Sample:
    x: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame


def validate_inputs(x, extra=()):
    columns = [*COLUMNS, *extra]
    if (
        tuple(extra) not in ((), SPATIAL)
        or not isinstance(x, pd.DataFrame)
        or not x.columns.is_unique
        or set(x) != set(columns)
        or not set(x) <= DEFAULT_FEATURES
    ):
        raise ValueError("Missing, duplicate or prohibited feature")
    x = x[columns].copy()
    for name in CATEGORIES:
        if not x[name].dropna().map(lambda v: isinstance(v, str) and bool(v.strip())).all():
            raise ValueError(f"Malformed category {name}")
        x[name] = x[name].astype(object).where(x[name].notna(), np.nan)
    num = x.drop(columns=list(CATEGORIES))
    if any(
        not pd.api.types.is_numeric_dtype(t) and not num[k].isna().all()
        for k, t in num.dtypes.items()
    ):
        raise ValueError("Non-numeric feature")
    num = num.astype(float)
    radius = num.min_turn_radius_m
    num.loc[num.has_curve.eq(0) & radius.eq(np.inf), "min_turn_radius_m"] = np.nan
    if np.isinf(num.to_numpy()).any() or not num[list(INDICATORS)].isin([0, 1]).all().all():
        raise ValueError("Invalid numeric feature or structural flag")
    if (num.min_turn_radius_m.dropna() <= 0).any() or (
        num.has_curve.eq(0) & num.min_turn_radius_m.notna()
    ).any():
        raise ValueError("Inconsistent curve radius")
    ratios = num.filter(regex="_ratio$")
    if ((ratios < -1e-10) | (ratios > 1 + 1e-10)).any().any() or (num.speed_kmh <= 0).any():
        raise ValueError("Invalid fraction or speed")
    if (num.has_stop.ne(num.stop_sign_count.gt(0)) & num.stop_sign_count.notna()).any():
        raise ValueError("Stop indicator disagrees with stop count")
    x[num.columns] = num
    return x


def eligible(y, d):
    return (
        np.isfinite(y)
        & y.between(0, 1)
        & d.route_evaluable_sample_count.ge(1800)
        & d.route_coverage_ratio.between(0.9, 1)
    )


def load(folder):
    folder = Path(folder)
    manifest = read(folder / "feature_eligibility.json")
    if manifest["default_columns"] != COLUMNS:
        raise ValueError("Feature contract changed")

    def table(name, columns=None):
        use = None if columns is None else ["scenario_id", *columns]
        t = pd.read_csv(folder / f"{name}.csv", usecols=use, index_col="scenario_id")
        if t.index.hasnans or not t.index.is_unique:
            raise ValueError(f"Nonunique scenario_id in {name}")
        return t

    splits = table("splits")
    if not splits.split.isin(["train", "validation", "test"]).all():
        raise ValueError("Unknown split")

    def align(name, columns=None):
        t = table(name, columns)
        if len(t) != len(splits) or not splits.index.isin(t.index).all():
            raise ValueError(f"Unmatched scenario_id in {name}")
        return t.loc[splits.index]

    meta = align("metadata")
    if not meta[splits.columns].equals(splits):
        raise ValueError("Split manifest mismatch")
    if meta[["road_id", "parent_id", "geometry_hash", "weather_id"]].isna().any().any():
        raise ValueError("Missing group identifier")
    check_isolation(meta)
    if meta.physical_hash.dropna().duplicated().any():
        raise ValueError("Duplicate physical scenario")
    ids = splits.index[splits.split != "test"]
    y = align("targets", [PRIMARY]).loc[ids, PRIMARY].astype(float)
    d = align(
        "diagnostics",
        ["route_evaluable_sample_count", "route_coverage_ratio", "mixed_surface_detected"],
    ).loc[ids]
    m = meta.loc[ids].join(d, validate="one_to_one")
    if (m.quality == "eligible").any() and m.loc[
        m.quality == "eligible", ["physical_hash", "weather_hash"]
    ].isna().any().any():
        raise ValueError("Missing eligible fingerprint")
    mask = eligible(y, d)
    if not mask.equals(m.quality.eq("eligible")):
        raise ValueError("Eligibility mismatch")
    x = validate_inputs(pilot_inputs(align("features").loc[mask.index[mask]]))
    result = {}
    for split in ("train", "validation"):
        idx = m.index[mask & m.split.eq(split)]
        if not len(idx):
            raise ValueError("Empty eligible split")
        result[split] = Sample(x.loc[idx], y.loc[idx], m.loc[idx])
    return result


def prepare(folder):
    """Audit fingerprints without using reserved responses. Review training inputs only."""
    from slopeaware.dataset.checkpoint import atomic
    from slopeaware.dataset.review import feature_review

    folder = Path(folder)
    if folder.name.startswith("pilot_"):
        raise ValueError("Pilot datasets are read-only")
    m = pd.read_csv(folder / "metadata.csv", index_col="scenario_id")
    check_isolation(m)
    keys = ["parent_id", "geometry_hash", "weather_hash", "physical_hash", "scenario_id"]
    content = m.reset_index()
    overlaps = {}
    for pilot in ("pilot_v1", "pilot_v2"):
        prior = pd.read_csv(folder.parent / pilot / "metadata.csv", usecols=keys)
        overlaps[pilot] = {k: len(set(content[k].dropna()) & set(prior[k].dropna())) for k in keys}
    if any(sum(row.values()) for row in overlaps.values()):
        raise ValueError(f"Pilot content overlap {overlaps}")
    idx = m.index[m.split == "train"]
    raw = pd.read_csv(folder / "features.csv", index_col="scenario_id").loc[idx]
    targets = pd.read_csv(
        folder / "targets.csv", usecols=["scenario_id", PRIMARY], index_col="scenario_id"
    ).loc[idx]
    review = feature_review(raw, m.loc[idx], targets)
    prior = read(folder.parent / "pilot_v2" / "feature_eligibility.json")
    if review["default_columns"] != prior["default_columns"]:
        raise ValueError("Candidate features differ from pilot_v2")
    atomic(folder / "feature_eligibility.json", review)
    d = pd.read_csv(folder / "diagnostics.csv", usecols=["worker_peak_mib"])
    audit = dict(
        overlap=overlaps,
        roads=m.groupby("split").parent_id.nunique().to_dict(),
        split_quality=pd.crosstab(m.split, m.quality).to_dict("index"),
        split_design=pd.crosstab(m.split, m.design).to_dict("index"),
        worker_peak_mib=d.worker_peak_mib.max(),
        train_material=pd.crosstab(m.loc[idx].material, m.loc[idx].quality).to_dict("index"),
    )
    atomic(folder / "ml_audit.json", audit)
    return audit
