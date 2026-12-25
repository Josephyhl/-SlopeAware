import json
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from slopeaware.dataset.checkpoint import atomic, read
from slopeaware.dataset.configuration import digest
from slopeaware.dataset.schema import CATEGORIES

from .cross_validation import BASE, folds, sample
from .models import build, selection


def config():
    return read(Path("configs/ml_optimization.json"))


class Native(TransformerMixin, BaseEstimator):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, x, y=None):
        self.feature_names_in_ = np.array(self.columns)
        return self

    def transform(self, x):
        frame = x[self.columns].copy()
        for k in set(self.columns) & set(CATEGORIES):
            frame[k] = frame[k].fillna("__missing__").astype(str)
        return frame

    def get_feature_names_out(self):
        return self.feature_names_in_


def pipeline(cfg, kind, params, x, columns=None):
    if kind not in cfg["ranges"]:
        raise ValueError("Unknown model")
    if columns is not None and not set(columns) <= set(x):
        raise ValueError("Unapproved columns")
    keep = selection(x)[0]
    selected = [k for k in keep if columns is None or k in columns]
    if kind == "catboost":
        estimator = CatBoostRegressor(
            **params,
            loss_function="RMSE",
            random_seed=cfg["seed"],
            thread_count=cfg["workers"],
            verbose=False,
            allow_writing_files=False,
            cat_features=[k for k in selected if k in CATEGORIES],
        )
        return Pipeline([("preprocess", Native(selected)), ("model", estimator)])
    if kind == "xgboost_logistic":
        # Cross-entropy on fractional targets keeps raw predictions inside [0, 1].
        params = params | dict(objective="reg:logistic")
    model = build(
        cfg | dict(models={"xgboost": dict(tree_method="hist", device="cpu") | params}),
        "xgboost",
        selected,
    )
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor

        params = {"subsample_freq": 1} | params
        model["preprocess"].set_output(transform="pandas")
        model.steps[-1] = (
            "model",
            LGBMRegressor(
                **params,
                objective="regression",
                random_state=cfg["seed"],
                n_jobs=cfg["workers"],
                verbosity=-1,
                force_col_wise=True,
            ),
        )
    return model


def baseline(cfg, kind):
    if kind in ("xgboost", "xgboost_logistic"):
        return dict(gamma=0.0) | {
            k: v for k, v in BASE["models"]["xgboost"].items() if k in cfg["ranges"][kind]
        }
    return cfg["baseline"][kind].copy()


def parameters(trial, ranges):
    params = {}
    for k, (kind, lo, hi) in ranges.items():
        if kind not in ("int", "log", "float") or lo >= hi or (kind == "log" and lo <= 0):
            raise ValueError(k)
        params[k] = (
            trial.suggest_int(k, lo, hi)
            if kind == "int"
            else trial.suggest_float(k, lo, hi, log=kind == "log")
        )
    return params


def search(cfg, kind, data, indices):
    root = Path(cfg["studies"])
    root.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        storage=f"sqlite:///{root / kind}.sqlite3",
        study_name=kind,
        load_if_exists=True,
        direction="minimize",
    )
    key = digest(
        [
            cfg["ranges"][kind],
            baseline(cfg, kind),
            cfg["seed"],
            [data.x.index[b].tolist() for a, b in indices],
        ]
    )
    if study.user_attrs.get("key", key) != key:
        raise ValueError("Incompatible study")
    study.set_user_attr("key", key)
    base = baseline(cfg, kind)
    for t in study.trials:
        if t.state.name == "RUNNING":
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
            if t.number:
                study.enqueue_trial(t.params)
    if not any(t.state.name in {"WAITING", "COMPLETE"} for t in study.trials):
        study.enqueue_trial({k: base[k] for k in cfg["ranges"][kind] if k in base})

    def run(trial):
        p = parameters(trial, cfg["ranges"][kind])
        if count == 0:
            p = base
        trial.set_user_attr("settings", p)
        scores = []
        for i, (a, b) in enumerate(indices):
            x = data.x.iloc[a]
            model = pipeline(cfg, kind, p, x)
            model.fit(x, data.y.iloc[a].to_numpy())
            pred = np.clip(model.predict(data.x.iloc[b]), 0, 1)
            scores.append(float(np.mean(abs(data.y.iloc[b].to_numpy() - pred))))
            trial.set_user_attr("folds", scores.copy())
            trial.report(np.mean(scores), i)
            if i == 2 and count > 0 and np.mean(scores) > 1.5 * study.best_value:
                raise optuna.TrialPruned()
        return np.mean(scores)

    budget = cfg["budgets"][kind]
    count = sum(t.state.name == "COMPLETE" for t in study.trials)
    initial = count
    start = perf_counter()
    while count < budget:
        study.sampler = optuna.samplers.TPESampler(seed=cfg["seed"] + len(study.trials))
        study.optimize(run, n_trials=1, n_jobs=1)
        t = study.trials[-1]
        count += int(t.state.name == "COMPLETE")
        eta = (perf_counter() - start) * (budget - count) / max(count - initial, 1)
        print(
            f"{kind} {count}/{budget} {t.state.name} best {study.best_value:.6f} ETA {eta:.0f}s",
            flush=True,
        )
    return study


def optimize(cfg):
    data = sample(cfg, "train")
    indices = folds(data, cfg)
    out = Path(cfg["results"])
    rows = []
    for i, (a, b) in enumerate(indices):
        y = data.y.iloc[b]
        rows.append(
            dict(
                fold=i,
                roads=data.meta.parent_id.iloc[b].nunique(),
                n=len(b),
                mean=y.mean(),
                sd=y.std(),
                zero=y.eq(0).sum(),
                one=y.eq(1).sum(),
                intermediate=y.between(0, 1, inclusive="neither").sum(),
            )
        )
    atomic(out / "fold_summary.csv", pd.DataFrame(rows))
    atomic(
        out / "folds.csv",
        pd.concat(
            [
                data.meta.iloc[b][["parent_id"]].assign(fold=i).reset_index()
                for i, (_, b) in enumerate(indices)
            ]
        ),
    )
    history = []
    best = {}
    importance = []
    for kind in cfg["budgets"]:
        study = search(cfg, kind, data, indices)
        for t in study.trials:
            scores = t.user_attrs.get("folds", [])
            history.append(
                dict(
                    model=kind,
                    trial=t.number,
                    status=t.state.name,
                    mae=t.value if t.state.name == "COMPLETE" else None,
                    sd=np.std(scores) if scores else None,
                    seconds=t.duration.total_seconds(),
                    params=json.dumps(t.user_attrs.get("settings", t.params)),
                    **{f"fold_{i}": v for i, v in enumerate(scores)},
                )
            )
        best[kind] = study.best_trial.user_attrs["settings"]
        atomic(out / "best_hyperparameters.json", best)
        frame = pd.DataFrame(history)
        atomic(out / "optimization_trials.csv", frame)
        atomic(out / "cross_validation_results.csv", frame[frame.status == "COMPLETE"])
        for k, v in optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=cfg["seed"])
        ).items():
            importance.append(dict(model=kind, parameter=k, importance=v))
        atomic(out / "hyperparameter_importance.csv", pd.DataFrame(importance))
