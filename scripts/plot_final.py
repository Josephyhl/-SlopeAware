from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.ml.evaluation import BINS, regions
from slopeaware.ml.final import config

CFG = config()
OUT = Path(CFG["results"])
FIG = Path(CFG["figures"])
SEL = CFG["selected"]
COLORS = dict(D="#257de0", A="#f47230", C="#00b894")
GRAY, INK = "#8a8a8a", "#191919"
FAMILIES = dict(
    xgboost_logistic_opt="XGBoost logistic\n(selected)",
    logistic_base="Logistic\nbaseline",
    xgboost_opt="XGBoost\nsquared error",
)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.edgecolor": "#9c9c9c",
        "axes.labelcolor": INK,
        "text.color": INK,
        "font.size": 10,
    }
)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=250)
    plt.close(fig)


def predictions():
    return pd.read_csv(OUT / "test_predictions.csv", index_col="scenario_id")


def grouped(ax, values, lower=None, upper=None, label="MAE"):
    """Bars per model family with one bar per feature configuration."""
    x = np.arange(len(FAMILIES))
    for j, key in enumerate("ACD"):
        names = [f"{f}_{key}" for f in FAMILIES]
        v = values.loc[names].to_numpy()
        err = None
        if lower is not None:
            err = [v - lower.loc[names].to_numpy(), upper.loc[names].to_numpy() - v]
        ax.bar(
            x + (j - 1) * 0.26,
            v,
            0.24,
            color=COLORS[key],
            label=f"Config {key}",
            yerr=err,
            error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2),
        )
    ax.set_xticks(x, list(FAMILIES.values()))
    ax.set_ylabel(label)
    ax.grid(axis="x", visible=False)


def model_comparison():
    ci = pd.read_csv(OUT / "test_intervals.csv")
    comp = pd.read_csv(OUT / "split_comparison.csv").query("split == 'test'").set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for ax, metric in zip(axes, ("mae", "rmse", "high_mae"), strict=True):
        c = ci[ci.metric == metric].set_index("model")
        title = dict(mae="MAE", rmse="RMSE", high_mae="High-target MAE")[metric]
        grouped(ax, comp[metric], c.lower, c.upper, title)
        ax.set_title(f"Test {title} (95% road bootstrap CI)", loc="left")
    axes[0].legend(frameon=False)
    save(fig, "test_model_comparison")


def predicted_vs_actual():
    p = predictions()
    fig, ax = plt.subplots(figsize=(5.2, 5), layout="constrained")
    hb = ax.hexbin(
        p.actual, p[SEL], gridsize=40, bins="log", cmap="Blues", mincnt=1, extent=(0, 1, 0, 1)
    )
    ax.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
    ax.set(
        xlabel="Simulated exceedance rate",
        ylabel="Predicted exceedance rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.set_title("Test predictions, selected model", loc="left")
    fig.colorbar(hb, ax=ax, label="Scenarios (log)")
    save(fig, "predicted_vs_actual")


def residuals():
    p = predictions()
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bins = np.linspace(-0.6, 0.6, 121)
    for key in ("A", "D"):
        r = p[f"xgboost_logistic_opt_{key}"] - p.actual
        ax.hist(
            r,
            bins,
            color=COLORS[key],
            alpha=0.55 if key == "A" else 0.85,
            label=f"Config {key}",
            log=True,
        )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set(xlabel="Prediction minus simulated rate", ylabel="Scenarios (log)")
    ax.set_title("Test residuals, XGBoost logistic", loc="left")
    ax.legend(frameon=False)
    save(fig, "residual_distribution")


def by_target():
    p = predictions()
    masks = regions(p.actual)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    x = np.arange(len(BINS))
    models = [
        ("xgboost_logistic_opt_D", COLORS["D"], "XGBoost logistic D"),
        ("xgboost_logistic_opt_A", COLORS["A"], "XGBoost logistic A"),
        ("logistic_base_D", GRAY, "Logistic baseline D"),
    ]
    for j, (m, color, label) in enumerate(models):
        v = [abs(p[m] - p.actual)[masks[b]].mean() for b in BINS]
        ax.bar(x + (j - 1) * 0.26, v, 0.24, color=color, label=label)
    for i, b in enumerate(BINS):
        ax.annotate(
            f"n={masks[b].sum()}",
            (i, 0),
            xytext=(0, -26),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#666666",
        )
    ax.set_xticks(x, BINS)
    ax.set(xlabel="Simulated exceedance rate", ylabel="MAE")
    ax.set_title("Test error by target range", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    save(fig, "error_by_target_range")


def subgroups():
    s = pd.read_csv(OUT / "test_subgroups.csv")
    groups = [
        "vehicle_type",
        "drivetrain",
        "tire_type",
        "speed_kmh",
        "grade_pct",
        "min_radius_m",
        "snow_depth_cm",
        "ice_coverage",
        "weather_family",
        "material",
    ]
    s = s[s.group.isin(groups) & s.lower.notna()]
    overall = (
        pd.read_csv(OUT / "split_comparison.csv")
        .query("split == 'test' and model == @SEL")
        .mae.iloc[0]
    )
    fig, axes = plt.subplots(2, 5, figsize=(17, 8.5), layout="constrained")
    for ax, g in zip(axes.flat, groups, strict=True):
        d = s[s.group == g].sort_values(SEL)
        y = np.arange(len(d))
        ax.errorbar(
            d[SEL],
            y,
            xerr=[d[SEL] - d.lower, d.upper - d[SEL]],
            fmt="o",
            color=COLORS["D"],
            ms=4,
            elinewidth=1,
        )
        ax.axvline(overall, color=GRAY, lw=0.8, ls="--")
        ax.set_yticks(y, [f"{lv} ({n})" for lv, n in zip(d.level, d.n, strict=True)], fontsize=7)
        ax.set_title(g.replace("_", " "), loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("Test MAE, selected model (95% road bootstrap CI; dashed line = overall)")
    save(fig, "subgroup_performance")


def calibration_curve():
    c = pd.read_csv(OUT / "calibration.csv")
    fig, ax = plt.subplots(figsize=(5.4, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    for key in ("A", "D"):
        d = c[(c.model == f"xgboost_logistic_opt_{key}") & (c.n > 0)]
        ax.errorbar(
            d.mean_predicted,
            d.mean_actual,
            yerr=1.96 * d.standard_error.fillna(0),
            fmt="-o",
            color=COLORS[key],
            ms=5,
            lw=2,
            label=f"Config {key}",
        )
    ax.set(
        xlabel="Mean predicted rate (10 equal-width bins)",
        ylabel="Mean simulated rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.set_title("Test calibration, XGBoost logistic", loc="left")
    ax.legend(frameon=False)
    save(fig, "calibration_curve")


def spatial():
    ci = pd.read_csv(OUT / "stress_intervals.csv")
    comp = pd.read_csv(OUT / "split_comparison.csv").query("split == 'stress'").set_index("model")
    cat = pd.read_csv(OUT / "spatial_categories.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    c = ci[ci.metric == "mae"].set_index("model")
    grouped(axes[0], comp.mae, c.lower, c.upper)
    axes[0].set_title("Spatial stress set MAE (95% CI)", loc="left")
    axes[0].legend(frameon=False)
    order = ["ice_placement", "uphill_stop", "steep_curve", "snow_placement"]
    x = np.arange(len(order))
    for j, key in enumerate("ACD"):
        d = cat[cat.model == f"xgboost_logistic_opt_{key}"].set_index("category").loc[order]
        bars = axes[1].bar(
            x + (j - 1) * 0.26, d.magnitude_ratio, 0.24, color=COLORS[key], label=f"Config {key}"
        )
        axes[1].bar_label(
            bars,
            ["ties" if v < 0.01 else "" for v in d.magnitude_ratio],
            fontsize=8,
            color="#666666",
            padding=2,
        )
    axes[1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.97))
    axes[1].axhline(1, color=INK, lw=0.8, ls="--")
    axes[1].set_xticks(x, [o.replace("_", " ") for o in order])
    axes[1].set_ylabel("Predicted / simulated difference")
    axes[1].set_title("Controlled pairs, XGBoost logistic", loc="left")
    axes[1].grid(axis="x", visible=False)
    save(fig, "spatial_stress_performance")


def validation_vs_test():
    comp = pd.read_csv(OUT / "split_comparison.csv")
    names = [f"{f}_{k}" for f in FAMILIES for k in "ACD"]
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    x = np.arange(len(names))
    styles = dict(
        train=("#cce3fd", "Train"), validation=("#84b9f3", "Validation"), test=("#1757ac", "Test")
    )
    for j, (split, (color, label)) in enumerate(styles.items()):
        v = comp[comp.split == split].set_index("model").mae.loc[names]
        ax.bar(x + (j - 1) * 0.26, v, 0.24, color=color, label=label)
    ax.set_xticks(
        x,
        [n.replace("xgboost_logistic_opt", "xgb_logistic") for n in names],
        rotation=30,
        ha="right",
    )
    ax.set_ylabel("MAE")
    ax.set_title("Train, validation and test MAE (eligible scenarios)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    save(fig, "validation_vs_test")


def speedup():
    bench = pd.read_csv(OUT / "inference_benchmark.csv")
    speed = pd.read_csv(OUT / "speedup.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    b = bench[bench.model == SEL]
    axes[0].plot(b.batch_size, b.median_ms, "-o", color=COLORS["D"], lw=2, label="Median")
    axes[0].plot(b.batch_size, b.p95_ms, "--o", color=GRAY, lw=2, label="P95")
    axes[0].set(
        xscale="log", yscale="log", xlabel="Batch size (scenarios)", ylabel="Latency per batch (ms)"
    )
    axes[0].set_title("Selected model inference latency", loc="left")
    axes[0].legend(frameon=False)
    s = speed[speed.model == SEL].set_index("workload")
    bars = axes[1].bar(
        ["Prepared inputs", "End to end"],
        s.speedup.loc[["prepared", "full"]],
        color=COLORS["D"],
        width=0.5,
    )
    axes[1].bar_label(bars, fmt="%.1f×", padding=3)
    axes[1].set_ylabel("Speedup over 2,000-trial Monte Carlo")
    axes[1].set_title("Speedup, mean of 30 validation scenarios", loc="left")
    axes[1].grid(axis="x", visible=False)
    save(fig, "inference_speedup")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (
        model_comparison,
        predicted_vs_actual,
        residuals,
        by_target,
        subgroups,
        calibration_curve,
        spatial,
        validation_vs_test,
        speedup,
    ):
        f()
