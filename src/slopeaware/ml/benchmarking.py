from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, read
from slopeaware.dataset.features import pilot_inputs
from slopeaware.dataset.generation import prepare_features, run_one
from slopeaware.dataset.sampling import make_plan
from slopeaware.dataset.validation import PRIMARY

from .artifacts import trusted_path
from .dataset import SPATIAL, load
from .inference import load_model


def stats(times, size=1):
    values = np.asarray(times) * 1000
    return dict(
        mean_ms=values.mean(),
        median_ms=np.median(values),
        p95_ms=np.quantile(values, 0.95),
        configurations_per_s=1000 * size / values.mean(),
        repetitions=len(times),
    )


def simulation_times(config, sample):
    plan, roads = make_plan(config)
    index = {r["scenario_id"]: r for r in plan if r["split"] == "validation"}
    times = []
    cases = []
    for sid in sample.index:
        row = index[sid]
        road = roads[row["road_id"]]
        start = perf_counter()
        result = run_one(config, row, road)
        full = perf_counter() - start
        if not np.isclose(result["targets"][PRIMARY], sample.loc[sid]):
            raise ValueError("Simulator replay mismatch")
        times.append(
            dict(scenario_id=sid, prepared_s=result["diagnostics"]["runtime_s"], full_s=full)
        )
        cases.append((row, road))
    return pd.DataFrame(times), cases


def load_timings(cfg, sizes, sources=None):
    # Initial loads include lazy module imports. Compare repeated deserialization separately.
    medians = []
    for name in sizes.model:
        path = trusted_path((sources or {}).get(name, cfg), name)
        load_model(path)
        timings = []
        for _ in range(5):
            start = perf_counter()
            predictor = load_model(path)
            timings.append(perf_counter() - start)
            del predictor
        medians.append(1000 * np.median(timings))
    return sizes.assign(warm_load_median_ms=medians)


def benchmark(cfg, val=None, sources=None):
    folder = Path(cfg["results"])
    config = read(Path(cfg["dataset"]) / "config.json")
    if val is None:
        val = load(cfg["dataset"])["validation"]
    n = cfg["repetitions"]
    order = val.x.sample(frac=1, random_state=cfg["seed"]).index
    # One additional scenario warms up the simulator and each end-to-end pipeline.
    measured, cases = simulation_times(config, val.y.loc[order[: n + 1]])
    measured = measured.iloc[1:].copy()
    results = []
    sizes = []
    speedups = []
    for name in cfg["models"]:
        path = trusted_path((sources or {}).get(name, cfg), name)
        start = perf_counter()
        predictor = load_model(path)
        elapsed = perf_counter() - start
        sizes.append(dict(model=name, bytes=path.stat().st_size, load_ms=elapsed * 1000))
        for size in (1, 10, 100, 1000):
            batches = [val.x.loc[order[(i + 1 + np.arange(size)) % len(order)]] for i in range(n)]

            def predict(x):
                return np.clip(predictor.pipeline.predict(x), 0, 1)

            predict(batches[0])
            predict(batches[1])
            timings = []
            for batch in batches:
                start = perf_counter()
                predict(batch)
                timings.append(perf_counter() - start)
            results.append(dict(model=name, batch_size=size, **stats(timings, size)))
            if size == 1:
                measured[name + "_prepared_s"] = timings
        times = []
        for row, road in cases:
            start = perf_counter()
            raw = pd.DataFrame([prepare_features(config, row, road)[0]])
            x = pilot_inputs(raw)
            if set(SPATIAL) <= set(val.x):
                x = x.join(raw[list(SPATIAL)])
            bounded = predictor.predict_batch(x).prediction_clipped.iat[0]
            times.append(perf_counter() - start)
            reference = val.x.loc[[row["scenario_id"]]]
            np.testing.assert_allclose(
                bounded, np.clip(predictor.pipeline.predict(reference)[0], 0, 1), atol=1e-6
            )
        measured[name + "_full_s"] = times[1:]
        for kind in ("prepared", "full"):
            mc = measured[kind + "_s"]
            model = measured[name + "_" + kind + "_s"]
            speedups.append(
                dict(
                    model=name,
                    workload=kind,
                    mc_mean_ms=1000 * mc.mean(),
                    model_mean_ms=1000 * model.mean(),
                    speedup=mc.mean() / model.mean(),
                    mc_median_ms=1000 * mc.median(),
                    model_median_ms=1000 * model.median(),
                    n=len(model),
                )
            )
        print(name, speedups[-2:], flush=True)
    atomic(folder / "inference_benchmark.csv", pd.DataFrame(results))
    atomic(folder / "model_sizes.csv", load_timings(cfg, pd.DataFrame(sizes), sources))
    atomic(folder / "speedup.csv", pd.DataFrame(speedups))
    atomic(folder / "paired_timings.csv", measured)
