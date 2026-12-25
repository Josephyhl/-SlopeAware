import os
import platform
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import pandas as pd

from .checkpoint import atomic, clean, now, progress, read, recover, save_batch
from .configuration import FEATURE_VERSION, digest, fingerprint, target_version, validate_config
from .features import schema
from .generation import TARGETS, peak_mib, worker
from .sampling import make_plan


def git(*args):
    result = subprocess.run(["git", *args], text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def pool(count):
    if count == 1:
        return nullcontext(None)
    for env in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env] = "1"
    return ProcessPoolExecutor(count, mp_context=get_context("spawn"))


def execute(cfg, rows, roads, executor):
    groups = defaultdict(list)
    for r in rows:
        groups[r["road_id"]].append(r)
    tasks = [(cfg, group, roads[k]) for k, group in groups.items()]
    chunks = map(worker, tasks) if executor is None else executor.map(worker, tasks)
    return [row for chunk in chunks for row in chunk]


def assemble(folder, plan, results, cfg):
    columns = list(schema(cfg))
    ordered = [results[r["scenario_id"]] for r in plan]
    for name in ("metadata", "features", "targets", "diagnostics"):
        rows = []
        for r, v in zip(plan, ordered, strict=True):
            base = r if name == "metadata" else dict(scenario_id=r["scenario_id"])
            rows.append(base | v[name])
        frame = pd.DataFrame(rows)
        if name == "metadata":
            for column in ("weather_hash", "physical_hash", "surface_condition", "unsupported"):
                if column not in frame:
                    frame[column] = None
        if name in ("features", "targets"):
            frame = frame.reindex(
                columns=["scenario_id", *(columns if name == "features" else TARGETS)]
            )
        atomic(folder / f"{name}.csv", frame)
        if name == "targets" and cfg.get("feature_version") == "7C":
            # Split labels so model code never needs to open the reserved test responses.
            for split in ("train", "validation", "test"):
                rows = [r["split"] == split for r in plan]
                if any(rows):
                    atomic(folder / f"labels_{split}.csv", frame[rows])
    failed = [
        dict(scenario_id=r["scenario_id"], error=r["diagnostics"]["error"])
        for r in ordered
        if r["metadata"]["quality"] == "failed"
    ]
    atomic(folder / "failed_scenarios.csv", pd.DataFrame(failed, columns=["scenario_id", "error"]))


def benchmark(cfg, plan, roads, folder):
    rows = [plan[i] for i in range(0, len(plan), cfg["per_road"])][:20]
    stats = []
    baseline = None
    for count in (1, 2, 4):
        if count > (os.cpu_count() or 1):
            continue
        start = perf_counter()
        with pool(count) as executor:
            results = execute(cfg, rows, roads, executor)
        elapsed = perf_counter() - start
        if any(v["metadata"]["quality"] == "failed" for v in results):
            raise ValueError([v["diagnostics"].get("error") for v in results])
        values = digest(clean([(v["targets"], v["features"]) for v in results]))
        if baseline is not None and baseline != values:
            raise ValueError("Worker results disagree")
        baseline = values
        stats.append(
            dict(
                workers=count,
                count=len(rows),
                seconds=elapsed,
                per_second=len(rows) / elapsed,
                peak_worker_mib=max(r["diagnostics"]["worker_peak_mib"] for r in results),
                speedup=(stats[0]["seconds"] / elapsed if stats else 1.0),
            )
        )
        print(stats[-1], flush=True)
    atomic(folder / "worker_benchmarks.csv", pd.DataFrame(stats))
    return max(stats, key=lambda r: r["per_second"])["workers"]


def generate(cfg, *, resume=False, retry=False, measure=False, limit_batches=None):
    start = perf_counter()
    validate_config(cfg)
    folder = Path(cfg["output_dir"])
    store = folder / "manifest.json"
    key = fingerprint(cfg)
    plan, roads = make_plan(cfg)
    frame = pd.DataFrame(plan)
    ids = set(frame.scenario_id)
    if len(ids) != cfg["configurations"] or frame.geometry_hash.nunique() != cfg["roads"]:
        raise ValueError("Nonunique scenario or base geometry")
    splits = frame[["scenario_id", "road_id", "parent_id", "split"]]
    if store.exists():
        if not resume:
            raise ValueError("Dataset exists. Use --resume to preserve existing work.")
        manifest = read(store)
        if (
            manifest["fingerprint"] != key
            or fingerprint(read(folder / "config.json")) != key
            or manifest["plan_hash"] != digest(plan)
            or read(folder / "feature_schema.json") != schema(cfg)
            or (folder / "scenario_manifest.csv").read_text() != frame.to_csv(index=False)
            or (folder / "splits.csv").read_text() != splits.to_csv(index=False)
        ):
            raise ValueError("Configuration, schema or planned assignments changed")
    else:
        version_id = target_version(cfg)
        manifest = dict(
            dataset=cfg["name"],
            created=now(),
            fingerprint=key,
            base_seed=cfg["seed"],
            feature_version=cfg.get("feature_version", FEATURE_VERSION),
            target_version=version_id,
            simulation_version=version_id,
            python=platform.python_version(),
            dependencies={
                k: version(k)
                for k in (
                    "numpy",
                    "pandas",
                    "geopandas",
                    "shapely",
                    "requests",
                    "matplotlib",
                    "folium",
                )
            },
            commit=git("rev-parse", "HEAD"),
            dirty=bool(git("status", "--porcelain")),
            plan_hash=digest(plan),
            configuration=cfg,
        )
        atomic(folder / "config.json", cfg)
        atomic(folder / "feature_schema.json", schema(cfg))
        atomic(folder / "scenario_manifest.csv", frame)
        atomic(folder / "splits.csv", splits)
        atomic(store, manifest)
    results, bad = recover(folder, key, ids)
    progress(folder, manifest, ids, results, bad)
    todo = [
        r
        for r in plan
        if r["scenario_id"] not in results
        or (retry and results[r["scenario_id"]]["metadata"]["quality"] == "failed")
    ]
    count = cfg["workers"]
    if measure and todo and not results:
        before = perf_counter()
        count = benchmark(cfg, plan, roads, folder)
        start += perf_counter() - before
        print("Selected workers", count, flush=True)
    batch = cfg["batch_size"]
    done = 0
    with pool(count) as executor:
        for i in range(0, len(todo), batch):
            part = execute(cfg, todo[i : i + batch], roads, executor)
            save_batch(folder, key, part)
            results.update({v["scenario_id"]: v for v in part})
            done += len(part)
            elapsed = perf_counter() - start
            speed = done / elapsed
            failed = sum(v["metadata"]["quality"] == "failed" for v in results.values())
            if (i // batch + 1) % cfg["checkpoint_frequency"] == 0 or done == len(todo):
                progress(folder, manifest, ids, results, bad)
            print(
                f"{len(results)}/{len(plan)} ({len(results) / len(plan):.1%}) {elapsed:.1f}s "
                f"ETA {(len(todo) - done) / speed:.1f}s {speed:.2f}/s failed {failed}",
                flush=True,
            )
            if limit_batches and i // batch + 1 >= limit_batches:
                return None
    assemble(folder, plan, results, cfg)
    from .validation import validate

    report = validate(folder)
    if done or "performance" not in manifest:
        elapsed = perf_counter() - start
        perf = dict(
            workers=count,
            seconds=elapsed,
            computed=done,
            seconds_per_configuration=elapsed / max(done, 1),
            per_second=done / elapsed,
            trials_per_second=done * cfg["samples"] / elapsed,
            parent_peak_mib=peak_mib(),
            median_worker_seconds=pd.read_csv(folder / "diagnostics.csv").elapsed_s.median(),
        )
        if "performance" in manifest:
            manifest["latest_recovery"] = perf
        else:
            manifest["performance"] = perf
    manifest["updated"] = now()
    atomic(store, manifest)
    return report
