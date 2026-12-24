from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import read

OUT = Path("outputs")
COLORS = ["#1c5675", "#008476", "#b05b26", "#814577"]
BINS = ["zero", "0-0.1", "0.1-0.25", "0.25-0.5", "0.5-0.75", "0.75-0.9", "0.9-1", "one"]
LABELS = ["0", "0–.10", ".10–.25", ".25–.50", ".50–.75", ".75–.90", ".90–1", "1"]
GROUPS = ["diverse", "boundary", "challenge", "stress"]


def plot(title, ylabel, wide=False):
    fig, ax = plt.subplots(figsize=(10, 6 if not wide else 7), layout="constrained")
    ax.set_title(title, loc="left", pad=14, weight="bold", color="#18344b")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"pilot_{name}.png", dpi=220)
    plt.close(fig)


def bars(ax, labels, series):
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    for i, (k, v) in enumerate(series.items()):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, v, width, color=COLORS[i], label=k)
    ax.set_xticks(x, labels)
    ax.legend(frameon=False)


def experiments(results):
    a = results["ablation"]
    fig, ax = plot("Matched training ablation  ·  100 scenarios per arm", "Percent")
    bars(
        ax,
        ["Original\nstrict", "Original\nmixture", "Boundary\nstrict", "Boundary\nmixture"],
        {
            label: [r[key] for r in a.values()]
            for label, key in [
                ("Eligible / planned", "eligible_pct"),
                ("Unresolved / planned", "unresolved_pct"),
                ("Interior / eligible", "intermediate_pct"),
            ]
        },
    )
    ax.set_ylim(0, 123)
    save(fig, "v2_ablation")
    s = results["sensitivity"]
    n = s["equal"]["n"]
    fig, ax = plot(f"Dominant contact assumptions  ·  {n} matched snow and ice cases", "Percent")
    labels = ["Strict", "Bounds only", "Equal", "Ice dominant", "Snow dominant"]
    bars(
        ax,
        labels,
        {
            "Eligible / planned": [r["eligible_pct"] for r in s.values()],
            "Mean exceedance × 100 (eligible)": [
                100 * r["mean"] if r["mean"] is not None else np.nan for r in s.values()
            ],
        },
    )
    for i, r in enumerate(s.values()):
        if r["mean"] is None:
            ax.text(i, 4, "No label", ha="center")
    ax.set_ylim(0, 125)
    ax.set_xlabel("Synthetic assumptions only")
    save(fig, "v2_mixed_surface_sensitivity")


def pilot(folder, data):
    x, m = data["features"], data["metadata"]
    report = read(folder / "sampling_report.json")
    cur = report["training"]
    base = report["reference_training"]
    fig, ax = plot("Pilot v2  ·  eligible training targets", "Eligible training labels (%)")

    def values(group):
        return [
            100 * group["all"]["eligible_bins"][k] / group["all"]["quality"]["eligible"]
            for k in BINS
        ]

    b = ax.bar(LABELS, values(cur), color=COLORS[0])
    ax.bar_label(b, fmt="%.1f")
    ax.margins(y=0.12)
    ax.set_xlabel("Route exceedance rate  ·  endpoints shown separately")
    save(fig, "v2_target_distribution")
    fig, ax = plot("Training target distribution  ·  eligible labels", "Share within pilot (%)")
    bars(
        ax,
        LABELS,
        {
            f"{label} (n = {g['all']['quality']['eligible']})": values(g)
            for label, g in (("Pilot v1", base), ("Pilot v2", cur))
        },
    )
    ax.set_xlabel("Route exceedance rate  ·  endpoints shown separately")
    save(fig, "v1_v2_training_comparison")
    fig, ax = plot("Training label availability by design", "Planned configurations (%)")
    bottom = np.zeros(4)
    for i, k in enumerate(["eligible", "partial", "unresolved", "failed"]):
        pct = np.array([100 * cur[g]["quality"][k] / cur[g]["n"] for g in GROUPS])
        ax.bar(GROUPS, pct, bottom=bottom, color=COLORS[i], label=k)
        bottom += pct
    ax.legend(ncol=4, frameon=False, loc="upper center")
    ax.set_ylim(0, 115)
    save(fig, "v2_eligibility")
    fig, ax = plot("Training weather coverage by design", "", True)
    freq = pd.crosstab(m.weather_family, m.design, normalize="columns")[GROUPS] * 100
    freq.index = freq.index.str.replace("_", " ")
    freq.plot.barh(ax=ax, color=COLORS, width=0.85)
    ax.legend(frameon=False)
    ax.set_xlabel("Within design (%)")
    ax.set_ylabel("")
    save(fig, "v2_sampling_coverage")
    fig, ax = plot("Missing raw training inputs", "", True)
    miss = x.isna().mean() * 100
    miss[miss > 0].sort_values().plot.barh(ax=ax, color=COLORS[0])
    ax.set_xlabel("Training configurations (%)  ·  includes optional measurements")
    save(fig, "v2_feature_missingness")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
    grade = x[["max_uphill_grade_pct", "max_downhill_grade_pct"]].max(axis=1)
    for ax, g in zip(axes.flat, GROUPS, strict=True):
        mask = m.design.eq(g)
        hist = ax.hist2d(
            grade[mask],
            x.speed_kmh[mask],
            bins=[np.arange(0, 22), np.arange(2.5, 47, 5)],
            cmap="Blues",
        )
        fig.colorbar(hist[3], ax=ax, label="Count")
        ax.set_title(g.capitalize())
    fig.supxlabel("Maximum absolute grade (%)")
    fig.supylabel("Speed (km/h)")
    fig.suptitle("Training inputs by design", weight="bold")
    save(fig, "v2_grade_speed_distribution")
    path = Path("data/experiments/pilot_v2_ablation/results.json")
    if path.exists():
        experiments(read(path))
