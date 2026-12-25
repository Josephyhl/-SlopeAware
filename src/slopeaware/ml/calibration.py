import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from slopeaware.dataset.checkpoint import atomic, now, read

from .artifacts import trusted_path
from .cross_validation import BASE, sample
from .dataset import GROUPS
from .evaluation import grouped_bootstrap, regions, subgroups
from .importance import permutation
from .inference import LIMIT, load_model


def calibration(y, p):
    frame = pd.DataFrame(dict(actual=np.asarray(y), predicted=np.asarray(p)))
    if not frame.apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("Calibration requires bounded values")
    frame["error"] = frame.predicted - frame.actual
    bins = np.minimum((frame.predicted * 10).astype(int), 9)
    groups = frame.groupby(bins)
    result = groups.agg(
        n=("actual", "size"),
        mean_predicted=("predicted", "mean"),
        mean_actual=("actual", "mean"),
        signed_error=("error", "mean"),
        mae=("error", lambda s: abs(s).mean()),
    ).reindex(range(10))
    result["n"] = result.n.fillna(0).astype(int)
    result["lower"] = result.index / 10
    result["upper"] = result.lower + 0.1
    return result


def collisions(train, val):
    prep = load_model(trusted_path(BASE, "ridge_regression")).pipeline["preprocess"]
    x = prep.transform(train.x)
    v = prep.transform(val.x)
    dist, idx = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit(x).kneighbors(v)
    nearest = train.x.iloc[idx[:, 0]].set_axis(val.x.index)
    same = (nearest.eq(val.x) | (nearest.isna() & val.x.isna())).fillna(False).all(axis=1)
    return pd.DataFrame(
        dict(
            scenario_id=val.x.index,
            neighbor=train.x.index[idx[:, 0]],
            distance=dist[:, 0],
            identical=same.to_numpy(),
            target_gap=abs(val.y.to_numpy() - train.y.iloc[idx[:, 0]].to_numpy()),
        )
    )


def analyze(cfg):
    out = Path(cfg["results"])
    train = sample(cfg, "train")
    val = sample(cfg, "validation")
    pred = (
        pd.read_csv(out / "validation_predictions.csv")
        .pivot(index="scenario_id", columns="model", values="bounded")
        .loc[val.x.index]
    )
    errors = pred.sub(val.y, axis=0)
    bins = []
    groups = []
    discrepancy = {}
    for name, p in pred.items():
        b = calibration(val.y, p)
        discrepancy[name] = float((b.n * b.signed_error.abs()).sum() / len(p))
        bins.append(b.assign(model=name))
        groups.append(subgroups(val, p).assign(model=name))
    atomic(out / "calibration_results.csv", pd.concat(bins))
    frame = pd.concat(groups, ignore_index=True)
    masks = {
        ("weather_family", k): val.meta.weather_family.eq(k)
        for k in val.meta.weather_family.unique()
    }
    masks["snow_cm", "[20.0, inf)"] = val.x.estimated_snow_depth_cm.ge(20)
    masks["freeze_transition", "crosses zero"] = val.x.min_temperature_c.lt(
        0
    ) & val.x.max_temperature_c.ge(0)
    for (key, level), mask in masks.items():
        e = errors.loc[mask]
        if key == "freeze_transition":
            extra = pd.DataFrame(
                dict(
                    model=pred.columns,
                    group=key,
                    level=level,
                    n=len(e),
                    weak=len(e) < 30,
                    mae=e.abs().mean().values,
                    rmse=np.sqrt((e**2).mean()).values,
                    signed_error=e.mean().values,
                )
            )
            frame = pd.concat([frame, extra], ignore_index=True)
        if len(e) >= 30:
            ci = grouped_bootstrap(
                e.abs(), val.meta.parent_id.loc[mask], cfg["bootstrap"], cfg["seed"]
            )
            ci = ci[ci.minus == ""].set_index("model")
            take = frame.group.eq(key) & frame.level.eq(level)
            for col in ["roads", "lower", "upper"]:
                frame.loc[take, col] = frame.loc[take, "model"].map(ci[col])
    atomic(out / "subgroup_metrics.csv", frame)
    gap = collisions(train, val)
    atomic(out / "feature_collision_analysis.csv", gap)
    near = gap[gap.distance <= gap.distance.quantile(0.1)]
    history = pd.read_csv(out / "optimization_trials.csv")
    scores = pd.read_csv(out / "model_comparison.csv")
    primary = cfg["primary"] + "_opt"
    names = [primary, *cfg["references"]]
    atomic(out / "primary_comparison.csv", comparison(cfg, scores, names))
    boot = pd.read_csv(out / "bootstrap_intervals.csv")
    atomic(
        out / "primary_bootstrap.csv", boot[boot.model.isin(names) & boot.minus.isin(["", *names])]
    )
    atomic(out / "rmse_diagnosis.csv", diagnose(val.y, pred[names]))
    importance(cfg, val, names)
    atomic(
        out / "summary.json",
        dict(
            selected=primary,
            selection="minimum mean grouped 5-fold CV MAE on training roads",
            validation_best=scores.model.iloc[0],
            pareto=scores.model[scores.pareto].tolist(),
            discrepancy=discrepancy,
            identical=int(gap.identical.sum()),
            nearest_decile=dict(
                n=len(near),
                mean_distance=float(near.distance.mean()),
                mean_abs_gap=float(near.target_gap.mean()),
                gap_ge_02=int(near.target_gap.ge(0.2).sum()),
            ),
            trial_seconds=history.groupby("model").seconds.sum().to_dict(),
        ),
    )
    atomic(
        out / "experiment_manifest.json",
        dict(
            config=cfg,
            created=now(),
            training=len(train.y),
            validation=len(val.y),
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            environment=read(Path(cfg["artifacts"]) / "dependency_versions.json"),
            target="route_exceedance_rate",
            metric="bounded MAE",
            primary=primary,
            references=cfg["references"],
            selection="grouped CV on training roads only; test split never loaded",
            limitations=LIMIT,
        ),
    )


def comparison(cfg, scores, names):
    cv = pd.read_csv(Path(cfg["results"]) / "cross_validation_results.csv")
    study = cv[cv.model == cfg["primary"]]
    # logistic_base is trial 0 of the logistic study, which starts from the baseline settings.
    cv_mae = {
        names[0]: study.mae.min(),
        "logistic_base": study[study.trial == 0].mae.iat[0],
        "xgboost_opt": cv[cv.model == "xgboost"].mae.min(),
    }
    speed = pd.read_csv(Path(cfg["results"]) / "speedup.csv").pivot(
        index="model", columns="workload", values="speedup"
    )
    keep = ["mae", "rmse", "r2", "intermediate_mae", "high_mae", "high_underestimation"]
    keep += ["p95_ae", "training_mae", "latency_ms"]
    frame = scores.set_index("model").loc[names, keep]
    frame["cv_mae"] = pd.Series(cv_mae)
    frame["train_gap"] = frame.mae - frame.training_mae
    frame["cv_gap"] = frame.mae - frame.cv_mae
    frame["prepared_speedup"] = speed.prepared
    frame["full_speedup"] = speed.full
    return frame.reset_index()


def diagnose(y, pred):
    rows = []
    masks = {"all": np.ones(len(y), bool), "zero": y.eq(0), "one": y.eq(1)}
    masks |= {k: v for k, v in regions(y).items() if k in ("intermediate", "high")}
    for name, p in pred.items():
        e = (p - y).to_numpy()
        top = np.sort(e**2)[::-1]
        for key, mask in masks.items():
            m = np.asarray(mask)
            rows.append(
                dict(
                    model=name,
                    region=key,
                    n=int(m.sum()),
                    mae=np.abs(e[m]).mean(),
                    rmse=np.sqrt((e[m] ** 2).mean()),
                    signed_error=e[m].mean(),
                    p99_ae=np.quantile(np.abs(e[m]), 0.99),
                    errors_ge_025=int((np.abs(e[m]) >= 0.25).sum()),
                    top1pct_sq_share=top[: len(e) // 100].sum() / top.sum(),
                )
            )
    return pd.DataFrame(rows)


def importance(cfg, val, names):
    out = Path(cfg["results"])
    features = read(Path(cfg["artifacts"]) / "model_manifest.json")[names[0]]["spec"]["features"]
    grouped = {}
    for k in features:
        grouped.setdefault(GROUPS[k], []).append(k)
    for file, groups in (("feature", {k: [k] for k in features}), ("group", grouped)):
        frames = [
            permutation(
                load_model(trusted_path(cfg, name)).pipeline,
                val.x,
                val.y.to_numpy(),
                groups,
                cfg["seed"],
                BASE["permutations"],
            ).assign(model=name)
            for name in names
        ]
        atomic(out / f"{file}_importance.csv", pd.concat(frames))
