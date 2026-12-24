"""Figures from exported validation and timing summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import read
from slopeaware.ml.configuration import options
from slopeaware.ml.evaluation import BINS

NAMES = dict(
    dummy_regressor="Mean",
    linear_regression="OLS",
    ridge_regression="Ridge",
    random_forest="Forest",
    xgboost="XGBoost",
    mlp="MLP",
)
COLORS = dict(
    zip(NAMES, ["#727889", "#00759A", "#6547A5", "#16836C", "#C06018", "#AC3767"], strict=True)
)
OUT = Path("outputs")


def save(fig, name, title):
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#203045")
    fig.savefig(OUT / f"ml_{name}.png", dpi=240)
    plt.close(fig)


def scores(folder, n):
    table = pd.read_csv(folder / "model_comparison.csv").set_index("model").loc[list(NAMES)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained", sharey=True)
    for ax, field, label in zip(axes, ["mae", "rmse", "r2"], ["MAE", "RMSE", "R²"], strict=True):
        bars = ax.barh(
            list(NAMES.values()), table["validation_" + field], color=list(COLORS.values())
        )
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.margins(x=0.28)
        ax.set_title(label)
    axes[0].invert_yaxis()
    save(fig, "model_comparison", f"Bounded validation predictions   ·   n = {n:,}")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for k, row in table.iterrows():
        a, b = row.train_mae, row.validation_mae
        ax.plot([a, b], [NAMES[k]] * 2, color=COLORS[k], lw=3)
        ax.scatter(a, NAMES[k], edgecolors=COLORS[k], facecolors="white", s=72, zorder=4)
        ax.scatter(b, NAMES[k], color=COLORS[k], s=58, zorder=5)
    ax.set_xlabel("Mean absolute error   ·   open circle = training, filled circle = validation")
    ax.grid(axis="x", alpha=0.22)
    ax.invert_yaxis()
    save(fig, "train_validation_gap", "Training and reference validation errors")


def predictions(frame, n):
    for scatter in (True, False):
        fig, axes = plt.subplots(
            2, 3, figsize=(11, 6), layout="constrained", sharex=True, sharey=True
        )
        for ax, k in zip(axes.flat, NAMES, strict=True):
            data = frame[frame.model == k]
            ax.set_title(NAMES[k], color=COLORS[k])
            if scatter:
                ax.plot([0, 1], [0, 1], color="#323C49", ls="--", lw=1)
                ax.scatter(data.actual, data.prediction_clipped, color=COLORS[k], s=9, alpha=0.32)
                ax.set_aspect("equal")
            else:
                ax.hist(data.residual, bins=np.linspace(-1, 1, 51), color=COLORS[k])
                ax.axvline(0, color="#303030", lw=1, ls="--")
        fig.supxlabel(
            "Simulator exceedance rate" if scatter else "Bounded prediction − simulator rate"
        )
        fig.supylabel("Bounded prediction" if scatter else "Validation configurations")
        name, title = (
            ("prediction_scatter", "Validation predictions")
            if scatter
            else ("residual_distribution", "Validation residuals")
        )
        save(fig, name, f"{title}   ·   n = {n:,} per model")


def errors(folder):
    data = pd.read_csv(folder / "subgroup_metrics.csv")
    for key, title, suffix in [
        ("target", "Simulator rate", "target_range"),
        ("tire_type", "Tire category", "tire"),
        ("speed_kmh", "Operating speed (km/h)", "speed"),
        ("grade_pct", "Maximum absolute grade (%)", "grade"),
    ]:
        frame = data[data.group == key]
        rows = frame.drop_duplicates("level").set_index("level")
        levels = BINS if key == "target" else rows.index
        table = (
            frame.pivot(index="level", columns="model", values="mae").loc[levels, list(NAMES)] * 100
        )
        fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
        im = ax.imshow(table, cmap="Blues", aspect="auto", vmin=0)
        ax.set_xticks(range(len(NAMES)), NAMES.values())
        for tick, color in zip(ax.get_xticklabels(), COLORS.values(), strict=True):
            tick.set_color(color)
        labels = [f"{s.replace('_', ' ')}   (n={rows.at[s, 'n']})" for s in levels]
        ax.set_yticks(range(len(levels)), labels)
        for (i, j), v in np.ndenumerate(table.to_numpy()):
            ax.text(
                j,
                i,
                f"{v:.1f}" if np.isfinite(v) else "—",
                ha="center",
                va="center",
                color="white" if v > im.norm.vmax * 0.6 else "#162639",
            )
        fig.colorbar(im, ax=ax, label="MAE (percentage points)")
        save(fig, "error_by_" + suffix, f"{title}   ·   validation error")


def importance(folder, best):
    for key in ("feature", "group"):
        table = pd.read_csv(folder / f"{key}_importance.csv")
        top = table[table.model == best].head(20).iloc[::-1]
        labels = top.feature.str.replace("_", " ")
        fig, ax = plt.subplots(figsize=(10, 8 if key == "feature" else 4.8), layout="constrained")
        ax.barh(
            labels,
            100 * top["mean"],
            xerr=100 * top.sd,
            color=COLORS[best],
            capsize=3,
            error_kw=dict(ecolor="#253646", lw=1.2),
        )
        ax.axvline(0, lw=0.7, color="#303030")
        ax.set_xlabel("Increase in validation MAE (percentage points)   ·   bars show ±1 SD")
        save(fig, key + "_importance", f"{NAMES[best]}   ·   {key} permutation importance")


def performance(folder):
    timings = pd.read_csv(folder / "inference_benchmark.csv")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for k in NAMES:
        t = timings[timings.model == k]
        ax.plot(t.batch_size, t.median_ms, "o-", lw=1.8, label=NAMES[k], color=COLORS[k])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_xlabel("Configurations per batch")
    ax.set_ylabel("Median latency (ms, log scale)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=3)
    save(fig, "inference_latency", "Warm inference including fitted preprocessing")
    speed = pd.read_csv(folder / "speedup.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, key, label in zip(
        axes, ["prepared", "full"], ["Prepared inputs", "Including feature generation"], strict=True
    ):
        rows = speed[speed.workload == key].set_index("model").loc[list(NAMES)]
        bars = ax.barh(list(NAMES.values()), rows.speedup, color=list(COLORS.values()))
        ax.bar_label(bars, fmt="%.2f×", padding=3)
        ax.margins(x=0.28)
        ax.set_title(label)
        ax.set_xlabel("Ratio of mean latencies")
    axes[0].invert_yaxis()
    save(fig, "speedup", "Single-route speedup over 2,000-trial simulation")
    hist = pd.read_csv(folder / "training_history.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.plot(hist.iteration, hist.loss, color=COLORS["mlp"], lw=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training loss (log scale)")
    ax.set_yscale("log")
    ax.grid(alpha=0.2)
    save(fig, "mlp_loss_curve", f"MLP optimization   ·   {len(hist)} iterations")


def main(cfg):
    folder = Path(cfg["results"])
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    frame = pd.read_csv(folder / "validation_predictions.csv")
    n = frame.scenario_id.nunique()
    scores(folder, n)
    predictions(frame, n)
    errors(folder)
    importance(folder, read(folder / "summary.json")["selected"])
    performance(folder)


if __name__ == "__main__":
    main(options())
