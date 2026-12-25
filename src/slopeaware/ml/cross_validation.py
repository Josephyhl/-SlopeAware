from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from slopeaware.dataset.checkpoint import read
from slopeaware.dataset.features import pilot_inputs
from slopeaware.dataset.splitting import check_isolation

from .dataset import COLUMNS, SPATIAL, Sample, eligible, validate_inputs

BASE = read(Path("configs/ml_baseline.json"))


def sample(cfg, split):
    if split not in ("train", "validation"):
        raise ValueError("Reserved split")
    folder = Path(cfg["dataset"])

    def table(name, columns=None):
        data = pd.read_csv(folder / f"{name}.csv", index_col="scenario_id", usecols=columns)
        if not data.index.is_unique:
            raise ValueError("Duplicate ID")
        return data

    splits = table("splits")
    m = table("metadata")
    if not m[splits.columns].equals(splits):
        raise ValueError("Changed split")
    check_isolation(m)
    ids = splits.index[splits.split == split]
    m = m.loc[ids]
    m = m[m.quality == "eligible"]
    # Each Phase 7B prediction export carries the original simulator response for this split.
    label = "training" if split == "train" else split
    saved = pd.read_csv(
        Path(BASE["results"]) / f"{label}_predictions.csv",
        usecols=["scenario_id", "actual", "model"],
    )
    y = saved[saved.model == "xgboost"].set_index("scenario_id").actual
    if not y.index.equals(m.index):
        raise ValueError("Response IDs differ from eligible split")
    d = table(
        "diagnostics",
        [
            "scenario_id",
            "route_evaluable_sample_count",
            "route_coverage_ratio",
            "mixed_surface_detected",
        ],
    ).loc[m.index]
    if not eligible(y, d).all():
        raise ValueError("Invalid eligibility")
    x = validate_inputs(pilot_inputs(table("features").loc[m.index]))
    if read(folder / "feature_eligibility.json")["default_columns"] != COLUMNS:
        raise ValueError("Changed allowlist")
    if cfg.get("surface_features"):
        extra = Path(cfg["surface_features"])
        report = read(extra / "reconstruction.json")
        if not report["matched"] or Path(report["source"]).resolve() != folder.resolve():
            raise ValueError("Reconstructed features do not match the stored dataset")
        table = pd.read_csv(extra / "features.csv", index_col="scenario_id")
        x = validate_inputs(x.join(table.loc[m.index, list(SPATIAL)]), SPATIAL).copy()
    return Sample(x, y, m.join(d))


def folds(data, cfg):
    if not data.meta.split.eq("train").all():
        raise ValueError("Optimization requires training groups")
    return list(
        GroupKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(
            data.x, groups=data.meta.parent_id
        )
    )


def nested(groups, seed, repeat):
    order = np.random.default_rng([seed, repeat]).permutation(np.unique(groups))
    for f in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        yield f, np.flatnonzero(np.isin(groups, order[: max(1, round(len(order) * f))]))
