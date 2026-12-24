import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from slopeaware.dataset.checkpoint import atomic, now, read
from slopeaware.dataset.features import SCHEMA
from slopeaware.dataset.pipeline import git
from slopeaware.dataset.validation import PRIMARY

from .artifacts import save_model, snapshot, trusted_path
from .dataset import COLUMNS, GROUPS, load
from .evaluation import metrics
from .inference import LIMIT, load_model
from .models import build, selection


def train(cfg, *, resume=False):
    data = load(cfg["dataset"])
    train = data["train"]
    val = data["validation"]
    x = train.x.reset_index(drop=True)
    columns, dropped = selection(x)
    folder = Path(cfg["artifacts"])
    results = Path(cfg["results"])
    for dest in (folder, results):
        dest.mkdir(parents=True, exist_ok=True)
    dataset = Path(cfg["dataset"])
    audit = read(dataset / "feature_eligibility.json")
    duplicates = [[a, b] for i, a in enumerate(columns) for b in columns[:i] if x[a].equals(x[b])]
    schema = dict(
        raw=list(SCHEMA),
        candidates=COLUMNS,
        selected=columns,
        groups={k: GROUPS[k] for k in COLUMNS},
        dropped=dropped,
        raw_exclusions=audit["excluded"],
        duplicates=duplicates,
        redundancy=audit["redundancy"],
        transformed={},
    )
    meta = read(dataset / "manifest.json")
    manifest = {}
    if resume and (folder / "model_manifest.json").exists():
        if read(folder / "training_config.json") != cfg:
            raise ValueError("Training configuration changed")
        manifest = read(folder / "model_manifest.json")
        for name, record in manifest.items():
            if (
                record["dataset_fingerprint"] != meta["fingerprint"]
                or record["selected_features"] != columns
            ):
                raise ValueError("Dataset or selected features changed")
            trusted_path(cfg, name)
            schema["transformed"][name] = record["transformed_features"]
    else:
        snapshot(folder)
        atomic(folder / "training_config.json", cfg)
    for name in cfg["models"]:
        if name in manifest:
            continue
        model = build(cfg, name, columns)
        with (
            threadpool_limits(limits=1, user_api="blas"),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            start = perf_counter()
            model.fit(x, train.y.to_numpy(float))
            seconds = perf_counter() - start
        for w in caught:
            warnings.warn(str(w.message), w.category, stacklevel=2)
        estimator = model["model"]
        transformed = model["preprocess"].get_feature_names_out().tolist()
        schema["transformed"][name] = transformed
        path = folder / (name + ".joblib")
        before = model.predict(val.x)
        saved = save_model(model, path)
        reloaded = load_model(path)
        after = reloaded.predict_batch(val.x).prediction_raw
        np.testing.assert_allclose(before, after, atol=1e-9, rtol=1e-7)
        extra = {}
        if hasattr(estimator, "coef_"):
            coef = estimator.coef_
            extra["coefficients"] = dict(
                min=coef.min(),
                max=coef.max(),
                mean=coef.mean(),
                sd=coef.std(),
                l2_norm=np.linalg.norm(coef),
                intercept=estimator.intercept_,
            )
            atomic(
                results / f"{name}_coefficients.csv",
                pd.DataFrame(dict(feature=transformed, coefficient=coef)),
            )
        if name == "mlp":
            extra.update(
                iterations=estimator.n_iter_,
                final_loss=estimator.loss_,
                converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
            )
            atomic(
                results / "training_history.csv",
                pd.DataFrame(
                    dict(iteration=range(1, estimator.n_iter_ + 1), loss=estimator.loss_curve_)
                ),
            )
        manifest[name] = dict(
            model=name,
            parameters=estimator.get_params(),
            dataset=meta["dataset"],
            dataset_fingerprint=meta["fingerprint"],
            plan_hash=meta["plan_hash"],
            training_n=len(x),
            validation_n=len(val.x),
            target=PRIMARY,
            seed=cfg["seed"],
            training_time=now(),
            git=git("rev-parse", "HEAD"),
            dirty=bool(git("status", "--porcelain")),
            limitations=LIMIT,
            raw_features=COLUMNS,
            selected_features=columns,
            transformed_features=transformed,
            training_seconds=seconds,
            warnings=[str(w.message) for w in caught],
            validation=metrics(val.y, np.clip(before, 0, 1)),
            validation_raw=metrics(val.y, before),
            reload_verified=True,
            **extra,
            **saved,
        )
        atomic(folder / "model_manifest.json", manifest)
        atomic(folder / "feature_schema.json", schema)
        print(name, len(transformed), seconds, manifest[name]["validation"]["mae"], flush=True)
