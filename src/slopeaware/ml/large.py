"""Phase 7C: large_v1 training, spatially enriched sampling and scaling."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, now, read
from slopeaware.dataset.configuration import digest
from slopeaware.dataset.features import pilot_inputs
from slopeaware.dataset.splitting import check_isolation
from slopeaware.dataset.validation import PRIMARY, distribution

from .artifacts import snapshot
from .benchmarking import benchmark
from .dataset import SPATIAL, Sample, validate_inputs
from .evaluation import grouped_bootstrap
from .experiments import artifact, evaluate
from .optimization import pipeline
from .surface import designs, models, pair_inputs, pairs, summarize

ICE = ("ice", "ice_uphill", "ice_downhill", "ice_stop", "ice_curve")


def config():
    return read(Path("configs/ml_optimization.json")) | read(Path("configs/ml_large.json"))


def load_split(folder, split):
    """Read one split. Test responses live in their own file and are never opened."""
    if split not in ("train", "validation"):
        raise ValueError("Reserved split")
    return read_split(folder, split)


def read_split(folder, split):
    folder = Path(folder)
    meta = pd.read_csv(folder / "metadata.csv", index_col="scenario_id")
    check_isolation(meta)
    m = meta[meta.split == split]
    y = pd.read_csv(
        folder / f"labels_{split}.csv", index_col="scenario_id", usecols=["scenario_id", PRIMARY]
    )[PRIMARY]
    if not y.index.equals(m.index):
        raise ValueError("Label IDs differ from split")
    keep = ["route_evaluable_sample_count", "route_coverage_ratio", "mixed_surface_detected"]
    d = pd.read_csv(folder / "diagnostics.csv", index_col="scenario_id").loc[m.index, keep]
    cfg = read(folder / "config.json")
    ok = m.quality.eq("eligible")
    if not (
        y[ok].between(0, 1).all()
        and d.route_evaluable_sample_count[ok].ge(cfg["minimum_evaluable"]).all()
        and d.route_coverage_ratio[ok].between(cfg["minimum_coverage"], 1).all()
    ):
        raise ValueError("Eligibility mismatch")
    ids = m.index[ok]
    f = pd.read_csv(folder / "features.csv", index_col="scenario_id").loc[ids]
    x = validate_inputs(pilot_inputs(f).join(f[list(SPATIAL)]), SPATIAL).copy()
    return Sample(x, y.loc[ids], m.loc[ids].join(d))


def disjoint(a, b):
    keys = ("geometry_hash", "weather_hash", "physical_hash")
    overlap = {k: len(set(a[k].dropna()) & set(b[k].dropna())) for k in keys}
    if any(overlap.values()):
        raise ValueError(f"Stress set overlaps training data {overlap}")
    return overlap


def score(model, train, data):
    s, raw = evaluate(model, train, data)
    e = abs(np.clip(raw, 0, 1) - data.y.to_numpy())
    batch = data.x.iloc[:1]
    model.predict(batch)
    times = []
    for _ in range(30):
        start = perf_counter()
        np.clip(model.predict(batch), 0, 1)
        times.append(perf_counter() - start)
    s.update(
        p99_ae=np.quantile(e, 0.99),
        errors_ge_025=int((e >= 0.25).sum()),
        latency_ms=1000 * np.median(times),
    )
    return s, np.clip(raw, 0, 1)


def ice_pairs(table):
    t = table[table.family.isin(ICE)]
    return dict(
        ice_ordering=t.ordered.mean(),
        ice_ties=int(t.predicted_tie.sum()),
        ice_magnitude=t.predicted_difference.mean() / t.target_difference.mean(),
        climb_magnitude=_ratio(t, "ice_uphill"),
        curve_magnitude=_ratio(t, "ice_curve"),
    )


def _ratio(t, family):
    g = t[t.family == family]
    return g.predicted_difference.mean() / g.target_difference.mean()


def compare(cfg, train, val, stress, inputs):
    out = Path(cfg["results"])
    rows, fitted, preds = [], {}, {"validation": {}, "stress": {}}
    for model, (kind, params) in models(cfg).items():
        for key in "ACD":
            name = f"{model}_{key}"
            m, info = artifact(cfg, name, kind, params, train, designs()[key])
            fitted[name] = m
            for label, data in (("validation", val), ("stress", stress)):
                s, p = score(m, train, data)
                preds[label][name] = p
                rows.append(
                    dict(
                        model=model,
                        features=key,
                        data=label,
                        inputs=len(info["spec"]["features"]),
                        training_seconds=info["training_seconds"],
                        **s,
                    )
                )
            print(name, round(rows[-2]["mae"], 6), round(rows[-1]["mae"], 6), flush=True)
    snapshot(Path(cfg["artifacts"]))
    atomic(out / "model_comparison.csv", pd.DataFrame(rows))
    for label, data in (("validation", val), ("stress", stress)):
        p = pd.DataFrame(preds[label], index=data.x.index)
        atomic(out / f"{label}_predictions.csv", p.assign(actual=data.y).reset_index())
        boot = grouped_bootstrap(
            p.sub(data.y, axis=0).abs(), data.meta.parent_id, cfg["bootstrap"], cfg["seed"]
        )
        same = (boot.model.str[:-2] == boot.minus.str[:-2]) | (
            boot.model.str[-1] == boot.minus.str[-1]
        )
        atomic(out / f"{label}_bootstrap.csv", boot[(boot.minus == "") | same])
    table = pairs(cfg, fitted, inputs)
    atomic(out / "spatial_pair_evaluation.csv", table)
    atomic(out / "spatial_by_factor.csv", summarize(table, ["model", "family", "factor"]))
    atomic(out / "spatial_by_family.csv", summarize(table, ["model", "family", "original"]))
    return fitted


def subsets(train, seed, repeat, budgets, pool):
    roads = train.meta.parent_id
    order = np.random.default_rng([seed, repeat]).permutation(np.unique(roads[pool]))
    sizes = roads[pool].value_counts().loc[order].cumsum()
    for n in budgets:
        if n > sizes.iloc[-1]:
            continue
        chosen = order[: int(np.searchsorted(sizes.to_numpy(), n)) + 1]
        yield n, np.flatnonzero(roads.isin(chosen).to_numpy())


def scaling(cfg, train, val, stress, inputs):
    out = Path(cfg["results"])
    path = out / "scaling_runs.csv"
    kind, params = models(cfg)[cfg["primary"] + "_opt"]
    columns = designs()["D"]
    signature = digest([kind, params, columns, train.x.index.tolist(), val.x.index.tolist()])
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    if any(r["signature"] != signature for r in records):
        raise ValueError("Incompatible scaling checkpoint")
    done = {(r["arm"], r["repeat"], r["budget"]) for r in records}
    reference = ~train.meta.design.eq("spatial").to_numpy()
    total, largest = len(train.y), int(reference.sum())
    budgets = sorted({*(min(b, total) for b in cfg["sizes"]), largest - largest % 500} - {0})
    for repeat in range(cfg["orderings"]):
        for arm, pool in (("enriched", np.ones(len(train.y), bool)), ("reference", reference)):
            for n, idx in subsets(train, cfg["seed"], repeat, budgets, pool):
                if (arm, repeat, n) in done or (repeat and n >= len(train.y)):
                    continue
                part = Sample(train.x.iloc[idx], train.y.iloc[idx], train.meta.iloc[idx])
                model = pipeline(cfg, kind, params, part.x, columns)
                start = perf_counter()
                model.fit(part.x, part.y.to_numpy())
                record = dict(
                    signature=signature,
                    arm=arm,
                    repeat=repeat,
                    budget=n,
                    configurations=len(idx),
                    roads=part.meta.parent_id.nunique(),
                    spatial_share=part.meta.design.eq("spatial").mean(),
                    seconds=perf_counter() - start,
                )
                for label, data in (("validation", val), ("stress", stress)):
                    s, _ = evaluate(model, part, data)
                    for k in ("mae", "rmse", "r2", "high_mae", "intermediate_mae", "p95_ae"):
                        record[f"{label}_{k}"] = s[k]
                record |= ice_pairs(pairs(cfg, {"m": model}, inputs))
                records.append(record)
                atomic(path, pd.DataFrame(records))
                print(arm, repeat, n, round(record["validation_mae"], 5), flush=True)
    frame = pd.DataFrame(records).drop(columns="signature")
    summary = frame.groupby(["arm", "budget"]).agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    atomic(out / "scaling_summary.csv", summary.reset_index())


def coverage(folder):
    meta = pd.read_csv(folder / "metadata.csv", index_col="scenario_id")
    cols = ["estimated_icy_ratio", "estimated_snow_covered_ratio"]
    f = pd.read_csv(
        folder / "features.csv", index_col="scenario_id", usecols=["scenario_id", *cols]
    )
    f = f.join(meta[["split", "design", "quality"]])
    f = f[f.quality != "failed"]
    partial = f[cols].apply(lambda s: s.gt(0) & s.lt(1)).rename(columns=lambda k: "partial_" + k)
    table = f[["split", "design"]].join(partial)
    by = table.groupby(["split", "design"]).mean().mul(100).round(3)
    by["n"] = table.groupby(["split", "design"]).size()
    return dict(
        by_split_design=by.reset_index().to_dict("records"),
        by_split=table.groupby("split")[list(partial)].mean().mul(100).round(3).to_dict("index"),
        quality=pd.crosstab([meta.split, meta.design], meta.quality)
        .reset_index()
        .to_dict("records"),
        partial_icy_ratio=f.estimated_icy_ratio[partial.iloc[:, 0]].describe().round(4).to_dict(),
    )


def quality(cfg):
    report = {}
    for key in ("dataset", "stress", "reference"):
        folder = Path(cfg[key])
        manifest = read(folder / "manifest.json")
        files = [p for p in folder.rglob("*") if p.is_file()]
        diag = pd.read_csv(folder / "diagnostics.csv", usecols=["worker_peak_mib"])
        entry = dict(
            configurations=manifest["configuration"]["configurations"],
            performance=manifest.get("performance"),
            worker_peak_mib=float(diag.worker_peak_mib.max()),
            size_mb=round(sum(p.stat().st_size for p in files) / 2**20, 1),
            tables_mb=round(sum(p.stat().st_size for p in folder.glob("*.csv")) / 2**20, 1),
            feature_columns=len(read(folder / "feature_schema.json")),
            **coverage(folder),
        )
        labels = {}
        for split in ("train", "validation"):
            path = folder / f"labels_{split}.csv"
            if path.exists():
                labels[split] = distribution(pd.read_csv(path)[PRIMARY])
        entry["labels"] = labels
        report[key] = entry
    perf = report["dataset"]["performance"]
    report["estimate_100k_hours"] = perf["seconds_per_configuration"] * 100000 / 3600
    report["ml_inputs"] = {k: len(v) for k, v in designs().items()}
    atomic(Path(cfg["results"]) / "data_quality.json", report)
    return report


def run(cfg):
    out = Path(cfg["results"])
    train = load_split(cfg["dataset"], "train")
    val = load_split(cfg["dataset"], "validation")
    stress = load_split(cfg["stress"], "validation")
    overlap = disjoint(
        pd.read_csv(Path(cfg["dataset"]) / "metadata.csv"),
        pd.read_csv(Path(cfg["stress"]) / "metadata.csv"),
    )
    inputs = pair_inputs(cfg)
    compare(cfg, train, val, stress, inputs)
    scaling(cfg, train, val, stress, inputs)
    names = [f"{cfg['primary']}_opt_D", f"{cfg['primary']}_opt_A", "logistic_base_D"]
    benchmark(cfg | dict(models=[*names, "xgboost_opt_D"]), val=val)
    quality(cfg)
    atomic(
        out / "experiment_manifest.json",
        dict(
            created=now(),
            config=cfg,
            training=len(train.y),
            validation=len(val.y),
            stress=len(stress.y),
            spatial_training_share=float(train.meta.design.eq("spatial").mean()),
            stress_overlap=overlap,
            selection="Phase 7B.2 grouped CV settings, no new search; test labels never read",
        ),
    )
