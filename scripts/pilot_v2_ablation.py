"""Matched synthetic comparisons on independent training-only roads."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, clean
from slopeaware.dataset.configuration import load_config
from slopeaware.dataset.pipeline import execute, pool
from slopeaware.dataset.review import saturation
from slopeaware.dataset.sampling import make_plan
from slopeaware.dataset.validation import PRIMARY
from slopeaware.friction.mixed_surface import Contact, draw_contacts
from slopeaware.friction.model import FrictionEstimate
from slopeaware.friction.parameters import Band

OUT = Path("data/experiments/pilot_v2_ablation")


def analytical():
    results = {}
    for name, w in (("A", 0.5), ("B", 0.8), ("D", 0.5)):
        low = Band(0.1, 0.1, 0.1)
        high = Band() if name == "D" else Band(0.3, 0.3, 0.3)
        pair = (
            Contact("ice", FrictionEstimate(low, low, low), w),
            Contact("fresh_snow", FrictionEstimate(high, high, high), 1 - w),
        )
        draws = draw_contacts(
            [None], [pair], 10000, np.random.default_rng(42), np.random.default_rng(2027), True
        )[:, 0, 0]
        results[name] = dict(
            mean=np.nanmean(draws), sd=np.nanstd(draws), unknown=int(np.isnan(draws).sum())
        )
        if name == "A":
            results["C"] = dict(sampled=np.mean(draws < 0.15), mean_substitution=float(0.2 < 0.15))
    if (
        abs(results["A"]["mean"] - 0.2) > 0.005
        or abs(results["A"]["sd"] - 0.1) > 0.005
        or abs(results["B"]["mean"] - 0.14) > 0.005
        or abs(results["C"]["sampled"] - 0.5) > 0.025
        or abs(results["D"]["unknown"] - 5000) > 250
    ):
        raise ValueError("Analytical check outside tolerance")
    return results


def run(cfg, plan, roads, executor, policy, weighting="equal"):
    start = perf_counter()
    cfg = cfg | dict(contact=dict(mixed_surface_policy=policy, weighting=weighting))
    rows = execute(cfg, plan, roads, executor)
    elapsed = perf_counter() - start
    if any(r["metadata"]["quality"] == "failed" for r in rows):
        raise RuntimeError([r["diagnostics"].get("error") for r in rows])
    m = pd.DataFrame([r["metadata"] for r in rows])
    y = pd.Series([r["targets"][PRIMARY] for r in rows])
    d = pd.DataFrame([r["diagnostics"] for r in rows])
    mixed = d.mixed_surface_detected
    summary = saturation(y, m.quality) | dict(
        seconds=elapsed,
        mixed_worker_mean_s=d.elapsed_s[mixed].mean(),
        weather=pd.Series([p["weather_family"] for p in plan]).value_counts().to_dict(),
        surfaces=m.surface_condition.value_counts().to_dict(),
    )
    return summary, d


def main():
    cfg = load_config("configs/dataset_pilot_v2.json") | dict(
        name="ablation",
        seed=7027,
        roads=20,
        configurations=100,
        fractions=[1, 0, 0],
        output_dir=str(OUT),
    )
    out = {"analytical": analytical(), "ablation": {}, "sensitivity": {}}
    atomic(OUT / "config.json", cfg)
    held = pd.read_csv("data/datasets/pilot_v2/scenario_manifest.csv")
    with pool(4) as executor:
        for design, weights in (
            ("original", cfg["weights"]["design"]),
            ("boundary", {"boundary": 1}),
        ):
            plan, roads = make_plan(cfg | dict(training_design=weights))
            frame = pd.DataFrame(plan)
            if (
                not frame.split.eq("train").all()
                or frame.geometry_hash.isin(held.geometry_hash).any()
            ):
                raise ValueError("Road overlap")
            atomic(OUT / f"{design}.csv", frame)
            if design == "original":
                execute(cfg, plan[:20], roads, executor)
            for policy in ("strict", "synthetic_mixture"):
                stats, d = run(cfg, plan, roads, executor, policy)
                out["ablation"][design + "_" + policy] = stats
                print(design, policy, stats["seconds"], flush=True)

        # Select by contact inventory only, before looking at any response.
        def icy_snow(groups):
            return any(
                {"fresh_snow", "ice"} <= {c["condition"] for c in g} for g in json.loads(groups)
            )

        subset = [r for r, v in zip(plan, d.contact_scenarios, strict=True) if icy_snow(v)]
        if not subset:
            raise ValueError("No snow and ice cases")
        atomic(OUT / "sensitivity.csv", pd.DataFrame(subset))
        for kind in ("strict", "scenario_bounds", "equal", "ice_dominant", "snow_dominant"):
            policy = kind if kind in ("strict", "scenario_bounds") else "synthetic_mixture"
            weight = kind if policy == "synthetic_mixture" else "equal"
            out["sensitivity"][kind] = run(cfg, subset, roads, executor, policy, weight)[0]
    atomic(OUT / "results.json", out)
    from pilot_plots import experiments

    experiments(clean(out))


if __name__ == "__main__":
    main()
