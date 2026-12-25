"""Phase 8A: one-time evaluation of the frozen Phase 7C models on the large_v1 test split."""

import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, now, read
from slopeaware.dataset.features import FULL_SCHEMA
from slopeaware.dataset.splitting import check_isolation

from .artifacts import checksum, save_model, trusted_path
from .benchmarking import benchmark
from .evaluation import grouped_bootstrap, metrics, regions, road_metrics
from .inference import LIMIT, load_model
from .large import ICE, load_split, read_split
from .surface import pair_inputs, pairs

FREEZE = "pre_test_freeze.json"
STATUS = "Evaluated once in Phase 8A. Do not use for model selection, tuning or early stopping."
CATEGORIES = dict(
    ice_placement=ICE,
    snow_placement=("snow_curve", "unplowed"),
    steep_curve=("ice_curve", "snow_curve", "bend"),
    uphill_stop=("ice_stop", "stop"),
)
INTERVALS = ("mae", "rmse", "r2", "intermediate_mae", "high_mae", "p95_ae")


def config():
    return (
        read(Path("configs/ml_optimization.json"))
        | read(Path("configs/ml_large.json"))
        | read(Path("configs/ml_final.json"))
    )


def names(cfg):
    return [f"{m}_{k}" for m in cfg["names"] for k in cfg["configurations"]]


def protected(cfg):
    files = [p for key in ("dataset", "stress", "artifacts") for p in Path(cfg[key]).glob("*.*")]
    return {str(p): checksum(p) for p in sorted(files) if p.is_file()}


def isolation(meta):
    check_isolation(meta)
    keys = ("parent_id", "geometry_hash", "weather_hash", "physical_hash")
    overlap = {k: int(meta.dropna(subset=[k]).groupby(k).split.nunique().gt(1).sum()) for k in keys}
    if any(overlap.values()):
        raise ValueError(f"Cross-split overlap {overlap}")
    return overlap


def freeze(cfg):
    """Record models, schemas and validation results before any test label is read."""
    path = Path(cfg["results"]) / FREEZE
    files = protected(cfg)
    if path.exists():
        record = read(path)
        if record["files"] != files:
            raise ValueError("Frozen models or data changed")
        return record
    manifest = read(Path(cfg["artifacts"]) / "model_manifest.json")
    val = pd.read_csv(Path(cfg["source"]) / "model_comparison.csv").query("data == 'validation'")
    val = val.set_index(val.model + "_" + val.features)
    models = {}
    for n in names(cfg):
        trusted_path(cfg, n)
        info = manifest[n]
        models[n] = dict(
            sha256=info["sha256"],
            bytes=info["bytes"],
            kind=info["spec"]["kind"],
            parameters=info["spec"]["parameters"],
            features=info["spec"]["features"],
            training_rows=info["spec"]["training_rows"],
            validation={k: float(val.loc[n, k]) for k in ("mae", "rmse", "r2", "high_mae")},
        )
    dataset = read(Path(cfg["dataset"]) / "manifest.json")
    record = dict(
        created=now(),
        selected=cfg["selected"],
        selection="Fixed in Phase 7C from grouped CV and validation results",
        models=models,
        isolation=isolation(pd.read_csv(Path(cfg["dataset"]) / "metadata.csv")),
        dataset={
            k: dataset[k] for k in ("fingerprint", "plan_hash", "feature_version", "target_version")
        },
        files=files,
    )
    Path(cfg["results"]).mkdir(parents=True, exist_ok=True)
    atomic(path, record)
    return record


def load_test(cfg):
    if not (Path(cfg["results"]) / FREEZE).exists():
        raise ValueError("Freeze models before reading test labels")
    freeze(cfg)
    log = Path(cfg["results"]) / "test_access.json"
    accesses = read(log)["accesses"] if log.exists() else []
    atomic(log, dict(dataset=cfg["dataset"], status=STATUS, accesses=[*accesses, now()]))
    return read_split(cfg["dataset"], "test")


def score(y, pred, parents):
    y, pred = np.asarray(y), np.clip(np.asarray(pred), 0, 1)
    s = metrics(y, pred)
    e = pred - y
    low = regions(y)["low"]
    s.update(
        p99_ae=np.quantile(abs(e), 0.99),
        road_macro_mae=road_metrics(y, pred, parents).mae.mean(),
        low_overestimation=np.maximum(e[low], 0).mean(),
        errors_ge_025=int((abs(e) >= 0.25).sum()),
    )
    return s


def intervals(y, preds, parents, repeats, seed):
    """Road-grouped bootstrap with the same draws for every model."""
    y = np.asarray(y)
    roads, codes = np.unique(np.asarray(parents), return_inverse=True)
    rows = [np.flatnonzero(codes == i) for i in range(len(roads))]
    draws = np.random.default_rng(seed).integers(0, len(roads), (repeats, len(roads)))
    values = {n: [] for n in preds}
    for d in draws:
        idx = np.concatenate([rows[i] for i in d])
        t = y[idx]
        mid, high = (t > 0) & (t < 1), t >= 0.75
        for n, p in preds.items():
            e = p[idx] - t
            a = abs(e)
            values[n].append(
                (
                    a.mean(),
                    np.sqrt((e**2).mean()),
                    1 - (e**2).sum() / ((t - t.mean()) ** 2).sum(),
                    a[mid].mean(),
                    a[high].mean(),
                    np.quantile(a, 0.95),
                )
            )
    out = []
    for n, v in values.items():
        lo, hi = np.quantile(np.array(v), [0.025, 0.975], axis=0)
        out += [
            dict(model=n, metric=k, lower=lo[j], upper=hi[j], replicates=repeats, roads=len(roads))
            for j, k in enumerate(INTERVALS)
        ]
    return pd.DataFrame(out)


def strata(sample):
    m, x = sample.meta, sample.x
    grade = x[["max_uphill_grade_pct", "max_downhill_grade_pct"]].max(axis=1)
    radius, icy = x.min_turn_radius_m, x.estimated_icy_ratio
    table = {
        k: m[k].astype(str)
        for k in (
            "vehicle_type",
            "drivetrain",
            "tire_type",
            "speed_kmh",
            "weather_family",
            "maintenance",
            "material",
        )
    }
    return pd.DataFrame(
        table
        | dict(
            mixed_surface=m.mixed_surface_detected.astype(str),
            grade_pct=pd.cut(grade, [0, 5, 10, 15, np.inf], right=False).astype(str),
            min_radius_m=pd.cut(radius, [0, 30, 50, 100, 250, np.inf], right=False)
            .astype(str)
            .where(radius.notna(), "straight"),
            snow_depth_cm=pd.cut(
                x.estimated_snow_depth_cm, [0, 1, 5, 10, 20, np.inf], right=False
            ).astype(str),
            ice_coverage=pd.Series(
                np.select([icy.le(0), icy.lt(1)], ["none", "partial"], "full"), x.index
            ).where(icy.notna(), "unknown"),
        )
    )


def subgroups(cfg, sample, preds, table):
    y, parents = sample.y.to_numpy(), sample.meta.parent_id.to_numpy()
    sel = cfg["selected"]
    rows = []
    for group in table:
        for level, idx in table.groupby(group).indices.items():
            e = preds[sel][idx] - y[idx]
            row = dict(
                group=group,
                level=level,
                n=len(idx),
                roads=len(set(parents[idx])),
                weak=len(idx) < 30,
                mean_target=y[idx].mean(),
                signed_error=e.mean(),
                rmse=np.sqrt((e**2).mean()),
            )
            row |= {n: abs(p[idx] - y[idx]).mean() for n, p in preds.items()}
            if len(idx) >= 30 and row["roads"] >= 10:
                b = grouped_bootstrap(
                    pd.DataFrame({sel: abs(e)}), parents[idx], cfg["bootstrap"], cfg["seed"]
                ).iloc[0]
                row |= dict(lower=b.lower, upper=b.upper)
            rows.append(row)
    return pd.DataFrame(rows)


def categories(table):
    rows = []
    for cat, families in CATEGORIES.items():
        for model, g in table[table.family.isin(families)].groupby("model"):
            sim, pred = g.target_difference.mean(), g.predicted_difference.mean()
            rows.append(
                dict(
                    category=cat,
                    model=model,
                    pairs=len(g),
                    non_ties=int(g.ordered.notna().sum()),
                    ordering=g.ordered.mean(),
                    predicted_ties=int(g.predicted_tie.sum()),
                    difference_mae=g.difference_ae.mean(),
                    simulated_difference=sim,
                    predicted_difference=pred,
                    magnitude_ratio=pred / sim,
                )
            )
    return pd.DataFrame(rows)


def failures(cfg, train, test, pred):
    y, x, m = test.y, test.x, test.meta
    pred = pd.Series(pred, y.index)
    e = pred - y
    combo = ["vehicle_type", "drivetrain", "tire_type", "material"]
    support = train.meta.groupby(combo).size().reindex(pd.MultiIndex.from_frame(m[combo])).fillna(0)
    flags = pd.DataFrame(
        dict(
            severe_underestimation=e <= -cfg["severe"],
            severe_overestimation=e >= cfg["severe"],
            freeze_transition=x.freeze_thaw_cycle_count.gt(0)
            | x.estimated_surface_temperature_c.abs().le(1),
            deep_snow=x.estimated_snow_depth_cm.ge(10),
            partial_ice=x.estimated_icy_ratio.gt(0) & x.estimated_icy_ratio.lt(1),
            rare_combination=support.to_numpy() < cfg["rare"],
            intermediate_target=y.gt(0) & y.lt(1),
        ),
        index=y.index,
    )
    top = e.abs().nlargest(cfg["top"]).index
    describe = [
        "parent_id",
        "design",
        "vehicle_type",
        "drivetrain",
        "tire_type",
        "traction_device",
        "speed_kmh",
        "material",
        "weather_family",
        "maintenance",
    ]
    inputs = [
        "max_uphill_grade_pct",
        "max_downhill_grade_pct",
        "min_turn_radius_m",
        "estimated_snow_depth_cm",
        "estimated_icy_ratio",
        "estimated_snow_covered_ratio",
        "estimated_surface_temperature_c",
        "freeze_thaw_cycle_count",
    ]
    largest = (
        m.loc[top, describe]
        .join(x.loc[top, inputs])
        .assign(
            actual=y[top],
            predicted=pred[top],
            error=e[top],
            combination_support=support.to_numpy()[y.index.get_indexer(top)],
        )
        .join(flags.loc[top])
    )
    modes = pd.DataFrame(
        [
            dict(
                flag=k,
                top_count=int(flags.loc[top, k].sum()),
                top_share=flags.loc[top, k].mean(),
                test_count=int(flags[k].sum()),
                test_share=flags[k].mean(),
                enrichment=flags.loc[top, k].mean() / flags[k].mean() if flags[k].any() else np.nan,
                mae_within=e[flags[k]].abs().mean() if flags[k].any() else np.nan,
                mae_outside=e[~flags[k]].abs().mean(),
            )
            for k in flags
        ]
    )
    profile = []
    for col in ("design", "vehicle_type", "tire_type", "drivetrain", "material", "weather_family"):
        share = m.loc[top, col].value_counts(normalize=True)
        base = m[col].value_counts(normalize=True)
        profile += [
            dict(
                column=col,
                level=k,
                top_share=v,
                test_share=base[k],
                enrichment=v / base[k],
                top_count=int(round(v * len(top))),
            )
            for k, v in share.items()
        ]
    return largest.reset_index(), modes, pd.DataFrame(profile)


def calibration(y, preds):
    y = np.asarray(y)
    edges = np.linspace(0, 1, 11)
    rows = []
    for n, p in preds.items():
        k = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        for b in range(10):
            t, q = y[k == b], p[k == b]
            rows.append(
                dict(
                    model=n,
                    bin=b,
                    lower=edges[b],
                    upper=edges[b + 1],
                    n=len(t),
                    mean_predicted=q.mean() if len(t) else np.nan,
                    mean_actual=t.mean() if len(t) else np.nan,
                    standard_error=t.std(ddof=1) / np.sqrt(len(t)) if len(t) > 1 else np.nan,
                )
            )
    table = pd.DataFrame(rows)
    table["gap"] = table.mean_predicted - table.mean_actual
    return table


def git():
    def run(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()

    return dict(commit=run("rev-parse", "HEAD"), dirty=bool(run("status", "--porcelain")))


def build_release(cfg, record, summary, counts):
    rel = Path(cfg["release"])
    rel.mkdir(parents=True, exist_ok=True)
    sel, art = cfg["selected"], Path(cfg["artifacts"])
    info = read(art / "model_manifest.json")[sel]
    source = trusted_path(cfg, sel)
    shutil.copy2(source, rel / "model.joblib")
    save_model(
        load_model(rel / "model.joblib").pipeline["preprocess"], rel / "preprocessing.joblib"
    )
    for f in ("dependency_versions.json", "requirements.lock"):
        shutil.copy2(art / f, rel / f)
    atomic(
        rel / "feature_schema.json",
        dict(
            inputs=info["inputs"],
            used=info["spec"]["features"],
            transformed=info["transformed"],
            definitions={k: FULL_SCHEMA[k] for k in info["inputs"] if k in FULL_SCHEMA},
        ),
    )
    atomic(
        rel / "model_config.json",
        dict(
            name=sel,
            version="1.0",
            kind=info["spec"]["kind"],
            parameters=info["spec"]["parameters"],
            seed=info["spec"]["seed"],
            target="route_exceedance_rate",
            output="Raw score clipped to [0, 1]",
            training_rows=info["spec"]["training_rows"],
            training_values=info["spec"]["training_values"],
            training_seconds=info["training_seconds"],
            limitations=LIMIT,
        ),
    )
    atomic(
        rel / "dataset_fingerprint.json",
        record["dataset"]
        | dict(
            dataset=cfg["dataset"],
            eligible=counts,
            files={k: v for k, v in record["files"].items() if k.startswith(cfg["dataset"])},
        ),
    )
    atomic(rel / "evaluation_summary.json", summary)
    atomic(
        rel / "manifest.json",
        dict(
            created=now(),
            version="1.0",
            model=sel,
            source=dict(path=str(source), sha256=info["sha256"]),
            python=platform.python_version(),
            platform=platform.platform(),
            **git(),
            seeds=dict(
                dataset=2029, stress=2030, model=info["spec"]["seed"], bootstrap=cfg["seed"]
            ),
            reproduce=[
                "python scripts/generate_dataset.py --config configs/dataset_large_v1.json",
                "python scripts/run_large_experiment.py",
                "python scripts/run_final_evaluation.py",
            ],
            test_set=STATUS,
        ),
    )
    sums = {p.name: checksum(p) for p in sorted(rel.iterdir()) if p.name != "checksums.sha256"}
    (rel / "checksums.sha256").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()))


def load_release(folder):
    folder = Path(folder)
    for line in (folder / "checksums.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        if checksum(folder / name) != digest:
            raise ValueError(f"Release file changed: {name}")
    return load_model(folder / "model.joblib")


def run(cfg):
    out = Path(cfg["results"])
    record = freeze(cfg)
    fitted = {n: load_model(trusted_path(cfg, n)).pipeline for n in names(cfg)}
    train = load_split(cfg["dataset"], "train")
    val = load_split(cfg["dataset"], "validation")
    stress = load_split(cfg["stress"], "validation")
    test = load_test(cfg)
    sel, B, seed = cfg["selected"], cfg["bootstrap"], cfg["seed"]

    meta = pd.read_csv(Path(cfg["dataset"]) / "metadata.csv")
    coverage = pd.crosstab(meta.split, meta.quality)
    coverage["eligible_share"] = coverage.eligible / coverage.sum(axis=1)
    atomic(out / "coverage.csv", coverage.reset_index())

    rows, preds = [], {"validation": {}, "test": {}, "stress": {}}
    data = dict(train=train, validation=val, test=test, stress=stress)
    for split, d in data.items():
        for n, m in fitted.items():
            p = np.clip(m.predict(d.x), 0, 1)
            if split in preds:
                preds[split][n] = p
            rows.append(dict(model=n, split=split, **score(d.y, p, d.meta.parent_id)))
    comparison = pd.DataFrame(rows)
    atomic(out / "split_comparison.csv", comparison)
    stored = comparison.query("split == 'validation'").set_index("model").mae
    drift = max(abs(stored[n] - record["models"][n]["validation"]["mae"]) for n in fitted)
    if drift > 1e-9:
        raise ValueError("Validation results differ from the frozen record")

    parents = test.meta.parent_id
    atomic(
        out / "test_predictions.csv",
        pd.DataFrame(preds["test"], index=test.y.index)
        .assign(actual=test.y, parent_id=parents)
        .reset_index(),
    )
    errors = pd.DataFrame(preds["test"], index=test.y.index).sub(test.y, axis=0).abs()
    atomic(out / "test_intervals.csv", intervals(test.y, preds["test"], parents, B, seed))
    atomic(out / "test_paired_bootstrap.csv", grouped_bootstrap(errors, parents, B, seed))
    atomic(out / "test_subgroups.csv", subgroups(cfg, test, preds["test"], strata(test)))

    sp = stress.meta.parent_id
    serr = pd.DataFrame(preds["stress"], index=stress.y.index).sub(stress.y, axis=0).abs()
    atomic(out / "stress_intervals.csv", intervals(stress.y, preds["stress"], sp, B, seed))
    atomic(out / "stress_paired_bootstrap.csv", grouped_bootstrap(serr, sp, B, seed))
    patch = pd.DataFrame(
        dict(
            patch_anchor=stress.meta.patch_anchor.astype(str),
            patch_mechanism=stress.meta.patch_mechanism.astype(str),
            ice_coverage=strata(stress).ice_coverage,
        )
    )
    atomic(out / "stress_by_patch.csv", subgroups(cfg, stress, preds["stress"], patch))
    table = pairs(cfg, fitted, pair_inputs(cfg))
    atomic(out / "spatial_pairs.csv", table)
    atomic(out / "spatial_categories.csv", categories(table))

    largest, modes, profile = failures(cfg, train, test, preds["test"][sel])
    atomic(out / "top_errors.csv", largest)
    atomic(out / "failure_modes.csv", modes)
    atomic(out / "top_error_profile.csv", profile)
    atomic(out / "calibration.csv", calibration(test.y, preds["test"]))

    bench = [sel, "xgboost_logistic_opt_A", "logistic_base_D", "xgboost_opt_D"]
    benchmark(cfg | dict(models=bench), val=val)

    ci = pd.read_csv(out / "test_intervals.csv").query("model == @sel").set_index("metric")
    test_row = comparison.query("split == 'test' and model == @sel").iloc[0]
    speed = pd.read_csv(out / "speedup.csv").query("model == @sel").set_index("workload")
    bench_table = pd.read_csv(out / "inference_benchmark.csv").query("model == @sel")
    summary = dict(
        model=sel,
        test={
            k: dict(estimate=float(test_row[k]))
            | (dict(lower=ci.lower[k], upper=ci.upper[k]) if k in ci.index else {})
            for k in (*INTERVALS, "median_ae", "p90_ae", "p99_ae", "max_ae", "road_macro_mae")
        },
        test_rows=int(test_row.n),
        splits=comparison.query("model == @sel")
        .set_index("split")[["n", "mae", "rmse", "r2", "high_mae"]]
        .to_dict("index"),
        speedup=speed.speedup.to_dict(),
        latency_ms=bench_table.set_index("batch_size")[["median_ms", "p95_ms"]].to_dict("index"),
        test_set=STATUS,
    )
    counts = {s: int(len(d.y)) for s, d in data.items() if s != "stress"}
    build_release(cfg, record, summary, counts)

    released = load_release(cfg["release"]).predict_batch(test.x).prediction_clipped.to_numpy()
    integrity = dict(
        protected_unchanged=protected(cfg) == record["files"],
        validation_drift=drift,
        release_max_difference=float(abs(released - preds["test"][sel]).max()),
        test_reads=len(read(out / "test_access.json")["accesses"]),
    )
    if not integrity["protected_unchanged"] or integrity["release_max_difference"] > 0:
        raise ValueError(f"Integrity check failed {integrity}")
    atomic(out / "integrity.json", integrity)
    atomic(
        out / "evaluation_manifest.json",
        dict(created=now(), config=cfg, summary=summary, integrity=integrity, **git()),
    )
    return summary
