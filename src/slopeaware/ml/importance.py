from pathlib import Path

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, read

from .artifacts import trusted_path
from .dataset import GROUPS, load
from .inference import load_model


def permutation(model, x, y, groups, seed, repeats):
    def mae(frame):
        return np.mean(np.abs(y - np.clip(model.predict(frame), 0, 1)))

    base = mae(x)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(x)) for _ in range(repeats)]
    rows = []
    for label, cols in groups.items():
        changes = []
        for order in orders:
            shuffled = x.copy()
            for col in cols:
                shuffled[col] = x[col].to_numpy()[order]
            changes.append(mae(shuffled) - base)
        rows.append(
            dict(
                feature=label,
                mean=np.mean(changes),
                sd=np.std(changes),
                repeats=repeats,
                baseline_mae=base,
                columns=len(cols),
            )
        )
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


def analyze(cfg):
    out = Path(cfg["results"])
    sample = load(cfg["dataset"])["validation"]
    best = read(out / "summary.json")["selected"]
    schema = read(Path(cfg["artifacts"]) / "feature_schema.json")
    individual = {k: [k] for k in schema["selected"]}
    grouped = {}
    for k in individual:
        grouped.setdefault(GROUPS[k], []).append(k)
    for file, groups in (("feature", individual), ("group", grouped)):
        frames = []
        for name in dict.fromkeys([best, "xgboost", "random_forest"]):
            pipeline = load_model(trusted_path(cfg, name)).pipeline
            result = permutation(
                pipeline, sample.x, sample.y.to_numpy(), groups, cfg["seed"], cfg["permutations"]
            )
            frames.append(result.assign(model=name))
            print(file, name, result.head(3).feature.tolist(), flush=True)
        atomic(out / f"{file}_importance.csv", pd.concat(frames))
