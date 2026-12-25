from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, now, read
from slopeaware.dataset.configuration import digest

from .artifacts import save_model, snapshot, trusted_path
from .cross_validation import BASE, sample
from .evaluation import grouped_bootstrap, metrics, road_metrics
from .inference import LIMIT, load_model
from .models import selection
from .objectives import asymmetric_params, weights
from .optimization import baseline, pipeline


def settings(cfg):
    out = Path(cfg["results"])
    cv = pd.read_csv(out / "cross_validation_results.csv")
    if cv.groupby("model").size().to_dict() != cfg["budgets"]:
        raise ValueError("Incomplete optimization")
    if cv.groupby("model").mae.min().idxmin() != cfg["primary"]:
        raise ValueError("Primary model is not the grouped CV selection")
    return read(out / "best_hyperparameters.json")


def evaluate(model, train, val):
    a = np.clip(model.predict(train.x), 0, 1)
    raw = model.predict(val.x)
    bounded = np.clip(raw, 0, 1)
    score = metrics(val.y, bounded)
    road = road_metrics(val.y, bounded, val.meta.parent_id)
    low = val.y.to_numpy() < 0.25
    score.update(
        training_mae=abs(a - train.y.to_numpy()).mean(),
        road_macro_mae=road.mae.mean(),
        low_overestimation=np.maximum(bounded[low] - val.y.to_numpy()[low], 0).mean(),
        raw_min=raw.min(),
        raw_max=raw.max(),
        out_of_range_pct=100 * ((raw < 0) | (raw > 1)).mean(),
        raw_mae=abs(raw - val.y.to_numpy()).mean(),
        transformed=len(model["preprocess"].get_feature_names_out()),
    )
    return score, raw


def artifact(cfg, name, kind, params, train, columns=None, strategy=None):
    if not train.meta.split.eq("train").all():
        raise ValueError("Training split required")
    root = Path(cfg["artifacts"])
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve() == Path(BASE["artifacts"]).resolve():
        raise ValueError("Cannot replace baselines")
    store = root / "model_manifest.json"
    manifest = read(store) if store.exists() else {}
    path = root / (name + ".joblib")
    keys = selection(train.x)[0]
    keep = [k for k in keys if columns is None or k in columns]
    spec = dict(
        kind=kind,
        parameters={k: str(v) if callable(v) else v for k, v in params.items()},
        weight=strategy,
        features=keep,
        seed=cfg["seed"],
        workers=cfg["workers"],
        dataset=cfg["dataset"],
        training_rows=digest(train.x.index.tolist()),
        training_values=digest(
            pd.util.hash_pandas_object(train.x.assign(response=train.y)).tolist()
        ),
    )
    if name in manifest:
        if manifest[name]["spec"] != spec:
            raise ValueError("Stored configuration changed")
        return load_model(trusted_path(cfg, name)).pipeline, manifest[name]
    m = pipeline(cfg, kind, params, train.x, columns)
    kw = {"model__sample_weight": weights(train.y, strategy)} if strategy else {}
    start = perf_counter()
    m.fit(train.x.reset_index(drop=True), train.y.to_numpy(), **kw)
    elapsed = perf_counter() - start
    info = save_model(m, path)
    reloaded = load_model(path).pipeline
    np.testing.assert_allclose(
        reloaded.predict(train.x.iloc[:50]), m.predict(train.x.iloc[:50]), atol=1e-7
    )
    info.update(
        spec=spec,
        training_seconds=elapsed,
        created=now(),
        limitations=LIMIT,
        target="route_exceedance_rate",
        inputs=list(train.x.columns),
        transformed=m["preprocess"].get_feature_names_out().tolist(),
    )
    manifest[name] = info
    atomic(store, manifest)
    return reloaded, info


def pareto(frame):
    a = frame[["mae", "high_underestimation"]].to_numpy()
    return [not ((a <= v).all(axis=1) & (a < v).any(axis=1)).any() for v in a]


def candidates(cfg, best, y):
    x = best["xgboost"]
    for kind, p in best.items():
        # The logistic baseline is the logistic_base candidate below.
        if kind not in ("xgboost", "xgboost_logistic"):
            yield kind + "_base", kind, baseline(cfg, kind), None
        yield kind + "_opt", kind, p, None
    for i in range(5):
        yield f"W{i}", "xgboost", x, f"W{i}"
    for w in (1, 1.5, 2, 3, 5):
        yield f"under_{w}", "xgboost", asymmetric_params(x, w, y.mean()), None
    for name, p in (("base", baseline(cfg, "xgboost")), ("opt", x)):
        yield "logistic_" + name, "xgboost", p | dict(objective="reg:logistic"), None


def compare(cfg):
    best = settings(cfg)
    out = Path(cfg["results"])
    train = sample(cfg, "train")
    val = sample(cfg, "validation")
    rows = []
    predictions = []
    old = read(Path(BASE["artifacts"]) / "model_manifest.json")

    def record(name, model, info):
        score, raw = evaluate(model, train, val)
        batch = val.x.iloc[:1]
        model.predict(batch)
        times = []
        for _ in range(cfg["repetitions"]):
            start = perf_counter()
            np.clip(model.predict(batch), 0, 1)
            times.append(perf_counter() - start)
        rows.append(
            dict(
                model=name,
                seconds=info["training_seconds"],
                bytes=info["bytes"],
                latency_ms=1000 * np.median(times),
                **score,
            )
        )
        predictions.append(
            pd.DataFrame(
                dict(
                    model=name,
                    scenario_id=val.x.index,
                    actual=val.y.to_numpy(),
                    raw=raw,
                    bounded=np.clip(raw, 0, 1),
                )
            )
        )
        print(name, round(score["mae"], 6), flush=True)

    for name in BASE["models"]:
        record(name, load_model(trusted_path(BASE, name)).pipeline, old[name])
    for name, kind, p, strategy in candidates(cfg, best, train.y):
        record(name, *artifact(cfg, name, kind, p, train, strategy=strategy))
    snapshot(Path(cfg["artifacts"]))
    by_name = {p.model.iloc[0]: p.raw for p in predictions}
    np.testing.assert_allclose(by_name["W0"], by_name["xgboost_opt"], atol=1e-6)
    assert all(np.isfinite(p.raw).all() for p in predictions)
    frame = pd.DataFrame(rows)
    frame["pareto"] = pareto(frame)
    frame = frame.sort_values("mae")
    atomic(out / "model_comparison.csv", frame)
    atomic(
        out / "objective_comparison.csv",
        frame[frame.model.str.startswith(("xgboost", "W", "under", "logistic"))],
    )
    atomic(out / "validation_predictions.csv", pd.concat(predictions))
    errors = pd.DataFrame({r.model.iat[0]: abs(r.actual - r.bounded) for r in predictions})
    atomic(
        out / "bootstrap_intervals.csv",
        grouped_bootstrap(errors, val.meta.parent_id, cfg["bootstrap"], cfg["seed"]),
    )
