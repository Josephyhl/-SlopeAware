import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import read
from slopeaware.dataset.reporting import statistics
from slopeaware.dataset.review import review, training
from slopeaware.dataset.validation import PRIMARY, tables, validate

OUT = Path(__file__).resolve().parents[1] / "outputs"
BLUE = "#276487"
TEAL = "#168379"
GREY = "#8d979d"


def chart(title, x, y, n):
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    ax.set(title=f"Synthetic pilot · {title}  (n = {n:,})", xlabel=x, ylabel=y)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"dataset_{name}.png", dpi=220)
    plt.close(fig)


def target_plots(x, m, y, report):
    bins = report["distributions"]["all"]["bins"]
    keys = [
        "zero",
        "0-0.1",
        "0.1-0.25",
        "0.25-0.5",
        "0.5-0.75",
        "0.75-0.9",
        "0.9-1",
        "one",
        "unknown",
    ]
    fig, ax = chart(
        "Route exceedance distribution", "Simulated frequency", "Configurations", len(y)
    )
    bars = ax.bar(range(9), [bins[k] for k in keys], color=[TEAL] + [BLUE] * 6 + [TEAL, GREY])
    ax.bar_label(bars, padding=3)
    ax.set_xticks(
        range(9),
        ["0", "(0, .10)", ".10–.25", ".25–.50", ".50–.75", ".75–.90", ".90–<1", "1", "Unknown"],
    )
    ax.margins(y=0.13)
    save(fig, "target_distribution")
    train = (m.split == "train") & (m.quality == "eligible")
    for name, key, label in (
        ("speed", "speed_kmh", "Experimental speed (km/h)"),
        ("tire", "tire_type", "Tire category"),
        ("grade", "max_uphill_grade_pct", "Maximum uphill grade (%)"),
        ("snow_depth", "estimated_snow_depth_cm", "Estimated mean snow depth (cm)"),
    ):
        a = x.loc[train, key]
        if name in ("grade", "snow_depth"):
            edges = (
                [0, 2, 5, 8, 12, 16, 21] if name == "grade" else [0, 1, 3, 6, 10, 15, 25, np.inf]
            )
            a = pd.cut(a, bins=edges, right=False)
        pairs = pd.DataFrame({"group": a, "target": y[train]}).dropna()
        fig, ax = chart("Eligible training set", label, "Route exceedance rate", len(pairs))
        grouped = list(pairs.groupby("group", observed=True))
        if grouped:
            bp = ax.boxplot(
                [d.target for _, d in grouped],
                patch_artist=True,
                widths=0.6,
                medianprops={"color": "#a74015", "linewidth": 2},
                flierprops={"markersize": 3},
            )
            for patch in bp["boxes"]:
                patch.set_facecolor("#b7d3e0")
            labels = [
                str(k).replace("_", " ").replace(".0,", ",").replace(".0)", ")") + f"\nn={len(d)}"
                for k, d in grouped
            ]
            ax.set_xticks(range(1, len(grouped) + 1), labels, fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        save(fig, "target_by_" + name)


def diagnostics(x, m, d, stats, folder):
    missing = (100 * x.isna().mean()).sort_values()
    missing = missing[missing > 0].tail(14)
    fig, ax = chart("Most missing features", "Missing observations (%)", "", len(x))
    bars = ax.barh([k.replace("_", " ") for k in missing.index], missing, color=BLUE)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_xlim(0, 112)
    save(fig, "feature_missingness")
    keys = [
        "total_distance_m",
        "max_uphill_grade_pct",
        "max_downhill_grade_pct",
        "steep_distance_m",
        "sharp_curve_distance_m",
        "steep_curve_distance_m",
        "unpaved_ratio",
        "private_ratio",
        "avg_temperature_c",
        "total_snowfall_cm",
        "estimated_snow_depth_cm",
        "speed_kmh",
    ]
    labels = [
        "Length",
        "Max ascent",
        "Max descent",
        "Steep length",
        "Sharp length",
        "Steep curve",
        "Unpaved share",
        "Private share",
        "Air temp.",
        "Snowfall",
        "Snow depth",
        "Speed",
    ]
    corr = stats["feature_correlations"].loc[keys, keys]
    fig, ax = plt.subplots(figsize=(8.6, 6.5), layout="constrained")
    im = ax.imshow(corr, cmap=plt.get_cmap("RdBu_r").with_extremes(bad=GREY), vmin=-1, vmax=1)
    ax.set_xticks(range(len(keys)), labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(keys)), labels, fontsize=9)
    ax.set_title(f"Synthetic pilot · feature correlations (n = {len(x):,})")
    fig.colorbar(im, ax=ax, label="Pairwise Pearson r")
    save(fig, "feature_correlations")
    fig, ax = chart("Primary label quality", "Road-grouped split", "Configurations", len(m))
    counts = pd.crosstab(m.split, m.quality).reindex(
        index=["train", "validation", "test"],
        columns=["eligible", "partial", "unresolved", "failed"],
        fill_value=0,
    )
    counts.plot.bar(stacked=True, ax=ax, rot=0, color=[TEAL, "#d9a44c", GREY, "#aa4232"])
    ax.set_xlabel("Road-grouped split")
    ax.legend(title=None)
    save(fig, "target_coverage")
    fig, ax = chart("Sampling balance", "Design stratum", "Configurations", len(m))
    counts = pd.crosstab(m.design, m.split).reindex(
        columns=["train", "validation", "test"], fill_value=0
    )
    counts.plot.bar(ax=ax, rot=0, color=[BLUE, TEAL, "#bf773f"])
    ax.set_xlabel("Design stratum")
    ax.legend(title=None)
    save(fig, "scenario_balance")
    path = folder / "worker_benchmarks.csv"
    if path.exists():
        b = pd.read_csv(path)
        fig, ax = chart(
            "Worker comparison", "Processes", "Configurations per second", int(b["count"].iloc[0])
        )
        bars = ax.bar(b.workers.astype(str), b.per_second, width=0.6, color=BLUE)
        ax.bar_label(
            bars, labels=[f"{v:.2f}/s  ·  {s:.2f}×" for v, s in zip(b.per_second, b.speedup)]
        )
        ax.margins(y=0.15)
    else:
        fig, ax = chart("Worker time", "Seconds per scenario", "Configurations", len(m))
        ax.hist(d.elapsed_s, color=BLUE)
    save(fig, "generation_performance")


def main(folder):
    report = validate(folder)
    data = tables(folder)
    v2 = "training_design" in read(folder / "config.json")
    if v2:
        review(folder, data)
        data = training(data)
    x, m, y = data["features"], data["metadata"], data["targets"]
    stats = statistics(x, y, m)
    for name, frame in stats.items():
        frame.to_csv(folder / f"{name}.csv")
    OUT.mkdir(exist_ok=True)
    if v2:
        from pilot_plots import pilot

        pilot(folder, data)
    else:
        target_plots(x, m, y[PRIMARY], report)
        diagnostics(x, m, data["diagnostics"], stats, folder)
    performance = read(folder / "manifest.json")["performance"]
    print(report["distributions"]["eligible_train" if v2 else "all"])
    print(performance)
    for n in (10000, 50000, 100000):
        print(
            f"{n:,} configurations extrapolated at {n / performance['per_second'] / 3600:.3f} hours"
        )
    print(sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    main(parser.parse_args().dataset)
