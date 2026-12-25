from pathlib import Path

import pandas as pd

from slopeaware.ml.benchmarking import benchmark
from slopeaware.ml.cross_validation import BASE, sample
from slopeaware.ml.optimization import config

if __name__ == "__main__":
    cfg = config()
    scores = pd.read_csv(Path(cfg["results"]) / "model_comparison.csv")
    names = [
        "xgboost",
        cfg["primary"] + "_opt",
        *cfg["references"],
        "lightgbm_opt",
        "catboost_opt",
        *scores.loc[scores.pareto, "model"],
    ]
    cfg["models"] = list(dict.fromkeys(names))
    benchmark(cfg, val=sample(cfg, "validation"), sources={k: BASE for k in BASE["models"]})
