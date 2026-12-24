from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, now, read

from .artifacts import trusted_path
from .dataset import load
from .evaluation import grouped_bootstrap, metrics, road_metrics, subgroups
from .inference import load_model


def compare(cfg):
    folder = Path(cfg["results"])
    data = load(cfg["dataset"])
    manifest = read(Path(cfg["artifacts"]) / "model_manifest.json")
    dataset = read(Path(cfg["dataset"]) / "manifest.json")
    scores = {k: [] for k in data}
    predictions = {k: [] for k in data}
    summaries = []
    roads = []
    groups = []
    errors = {}
    for name in cfg["models"]:
        info = manifest[name]
        if info["dataset_fingerprint"] != dataset["fingerprint"]:
            raise ValueError("Dataset fingerprint mismatch")
        estimator = load_model(trusted_path(cfg, name)).pipeline
        record = dict(
            model=name,
            training_seconds=info["training_seconds"],
            bytes=info["bytes"],
            transformed=len(info["transformed_features"]),
        )
        for split, sample in data.items():
            start = perf_counter()
            raw = estimator.predict(sample.x)
            elapsed = perf_counter() - start
            bounded = np.clip(raw, 0, 1)
            predictions[split].append(
                pd.DataFrame(
                    dict(
                        scenario_id=sample.x.index,
                        model=name,
                        actual=sample.y.to_numpy(),
                        prediction_raw=raw,
                        prediction_clipped=bounded,
                        residual=bounded - sample.y.to_numpy(),
                    )
                )
            )
            for kind, p in (("raw", raw), ("clipped", bounded)):
                score = metrics(sample.y, p)
                scores[split].append(
                    dict(model=name, kind=kind, prediction_seconds=elapsed, **score)
                )
            record.update({split + "_" + k: score[k] for k in ("mae", "rmse", "r2")})
            if split == "validation":
                record.update(
                    {
                        k: score[k]
                        for k in (
                            "intermediate_mae",
                            "central_mae",
                            "high_mae",
                            "high_underestimation",
                        )
                    }
                )
                parent = road_metrics(sample.y, bounded, sample.meta.parent_id)
                record.update(
                    road_macro_mae=parent.mae.mean(),
                    road_macro_rmse=parent.rmse.mean(),
                    road_p95_mae=parent.mae.quantile(0.95),
                )
                roads.append(parent.assign(model=name))
                groups.append(subgroups(sample, bounded).assign(model=name))
                errors[name] = abs(sample.y.to_numpy() - bounded)
        record["gap"] = record["validation_mae"] - record["train_mae"]
        summaries.append(record)
    for split, label in (("train", "training"), ("validation", "validation")):
        atomic(folder / f"{label}_metrics.csv", pd.DataFrame(scores[split]))
        atomic(
            folder / f"{label}_predictions.csv", pd.concat(predictions[split], ignore_index=True)
        )
    atomic(folder / "road_level_metrics.csv", pd.concat(roads, ignore_index=True))
    atomic(folder / "subgroup_metrics.csv", pd.concat(groups, ignore_index=True))
    intervals = grouped_bootstrap(
        pd.DataFrame(errors), data["validation"].meta.parent_id, cfg["bootstrap"], cfg["seed"]
    )
    atomic(folder / "bootstrap_intervals.csv", intervals)
    ranking = pd.DataFrame(summaries).sort_values(
        ["validation_mae", "road_macro_mae", "intermediate_mae"]
    )
    atomic(folder / "model_comparison.csv", ranking)
    best = ranking.iloc[0].model
    atomic(
        folder / "experiment_manifest.json",
        dict(
            config=cfg,
            timestamp=now(),
            dataset=dataset["fingerprint"],
            models={k: v["sha256"] for k, v in manifest.items()},
            selection="validation clipped MAE",
            test_evaluated=False,
        ),
    )
    atomic(folder / "summary.json", dict(selected=best, comparison=ranking.to_dict("records")))
    print(ranking.to_string(index=False))
