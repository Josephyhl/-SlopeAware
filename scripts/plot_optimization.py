from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.ml.optimization import config

CFG = config()
OUT = Path(CFG["results"])
FIG = Path(CFG["figures"])
PRIMARY = CFG["primary"] + "_opt"
BLUE = "#21658a"


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=250)
    plt.close(fig)


def search_plots(colors):
    history = table("cross_validation_results")
    importance = table("hyperparameter_importance")
    n = history.model.nunique()
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), layout="constrained", sharey=True)
    chart, plots = plt.subplots(1, n, figsize=(4.7 * n, 4), layout="constrained")
    for ax, plot, (name, h) in zip(axes, plots, history.groupby("model"), strict=True):
        color = colors[name + "_opt"]
        ax.scatter(h.trial, h.mae, s=12, color=color, alpha=0.6)
        ax.step(h.trial, h.mae.cummin(), where="post", color=color, label="Best so far")
        ax.set(title=name, xlabel="Trial ID (completed only)")
        ax.legend()
        g = importance[importance.model == name].sort_values("importance")
        plot.barh(g.parameter, g.importance, color=color)
        plot.set(title=name, xlabel="fANOVA importance")
    axes[0].set_ylabel("Mean grouped CV MAE")
    save(fig, "optimization_history")
    save(chart, "hyperparameter_importance")


def comparisons(scores, colors):
    objectives = table("objective_comparison")
    for name, df, cols in [
        ("optimized_model_comparison", scores, ["mae", "rmse", "high_mae"]),
        ("objective_comparison", objectives, ["mae", "low_overestimation", "high_underestimation"]),
        (
            "high_target_underestimation",
            scores.sort_values("high_underestimation"),
            ["high_underestimation"],
        ),
    ]:
        fig, axes = plt.subplots(
            1,
            len(cols),
            figsize=(11 if len(cols) > 1 else 7, len(df) * 0.3 + 1.3),
            layout="constrained",
            sharey=True,
            squeeze=False,
        )
        for ax, col in zip(axes[0], cols, strict=True):
            ax.barh(df.model, df[col], color=df.model.map(colors))
            ax.set_xlabel(col.replace("_", " ").replace("mae", "MAE").replace("rmse", "RMSE"))
        axes[0, 0].invert_yaxis()
        fig.suptitle("Reference validation • bounded predictions")
        save(fig, name)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    front = scores[scores.pareto]
    ax.plot(front.mae, front.high_underestimation, color="#64748b", lw=1, label="Pareto frontier")
    ax.scatter(scores.mae, scores.high_underestimation, c=scores.model.map(colors), s=38)
    for r in front.drop_duplicates(["mae", "high_underestimation"]).itertuples():
        ax.annotate(
            r.model, (r.mae, r.high_underestimation), xytext=(7, 0), textcoords="offset points"
        )
    ax.legend()
    ax.set(xlabel="Validation MAE", ylabel="Mean shortfall for target ≥ 0.75")
    save(fig, "optimization_pareto_front")


def ablations(colors):
    for name in ["incremental_ablation", "leave_one_group_out", "deployment_ablation"]:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        data = table(name)
        if name == "leave_one_group_out":
            ax.errorbar(
                data.mae_change,
                data.variant.str.removeprefix("minus_"),
                xerr=[data.mae_change - data.lower, data.upper - data.mae_change],
                fmt="o",
                capsize=4,
                color=BLUE,
            )
            ax.axvline(0, ls=":", color="gray")
            ax.set_xlabel("MAE change vs full model • paired 95% road bootstrap interval")
        else:
            labels = (
                [
                    "Weather",
                    "+ Terrain",
                    "+ Geometry",
                    "+ Road attributes",
                    "+ Vehicle",
                    "+ Surface",
                    "+ Spatial",
                ]
                if name.startswith("inc")
                else ["Observable", "With surface", "No maintenance", "No spatial", "Minimal"]
            )
            ax.barh(data.variant + "   " + labels, data.mae, color=BLUE)
            ax.set_xlabel("Validation MAE")
        ax.invert_yaxis()
        save(fig, name)
    data = table("spatial_by_speed_kmh")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, g in data.groupby("model"):
        for ax, col in zip(axes, ["difference_mae", "ordering"], strict=True):
            label = "Primary without spatial" if key == "minus_interaction" else key
            ax.plot(g.speed_kmh, g[col], "o-", color=colors[key], label=label)
            ax.set_xlabel("Operating speed (km/h)")
    axes[0].set_ylabel("MAE of within-pair differences")
    axes[1].set(ylabel="Ordering accuracy • non-tied targets", ylim=(-0.05, 1.05))
    axes[1].legend()
    save(fig, "spatial_pair_evaluation")
    g = table("learning_curves")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.errorbar(g.configurations, g.mae, yerr=g.sd, fmt="o", capsize=4, color=BLUE)
    r = np.geomspace(0.1, 10, 100)
    for f in table("learning_curve_fit").itertuples():
        curve = f.floor + f.gain * r**-f.exponent
        ax.plot(r * g.configurations.max(), curve, color=BLUE, alpha=0.3, lw=1)
    ax.axvline(g.configurations.max(), ls=":", color="gray")
    ax.set(
        xscale="log",
        xlabel="Eligible training configurations (power-law fits per ordering beyond dotted line)",
        ylabel="Validation MAE ± 1 SD across five orderings",
    )
    save(fig, "learning_curves")


def diagnostics(colors):
    timings = table("inference_benchmark")
    pred = table("validation_predictions")
    bins = table("calibration_results")
    names = [PRIMARY, *CFG["references"], "lightgbm_opt"]
    for name in ["optimized_prediction_scatter", "optimized_residuals"]:
        fig, axes = plt.subplots(
            2, 2, figsize=(9, 7), layout="constrained", sharex=True, sharey=True
        )
        for ax, key in zip(axes.flat, names, strict=True):
            p = pred[pred.model == key]
            ax.set_title(f"{key}   n = {len(p):,}")
            if name.endswith("scatter"):
                ax.plot([0, 1], [0, 1], "--", color="gray")
                ax.scatter(p.actual, p.bounded, s=5, color=colors[key], alpha=0.36)
            else:
                ax.hist(p.bounded - p.actual, bins=np.linspace(-1, 1, 61), color=colors[key])
                ax.axvline(0, ls=":", color="black")
        fig.supxlabel(
            "Simulator target"
            if name.endswith("scatter")
            else "Bounded prediction − simulator target"
        )
        fig.supylabel("Bounded prediction" if name.endswith("scatter") else "Configurations")
        save(fig, name)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for key in names:
        b = bins[bins.model == key]
        ax.plot(b.mean_predicted, b.mean_actual, "o-", ms=4, lw=1.3, color=colors[key], label=key)
    ax.legend()
    ax.set(
        xlabel="Mean bounded prediction",
        ylabel="Mean simulator target",
        title="Regression calibration by prediction decile-width bin",
    )
    save(fig, "regression_calibration")
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for name, g in timings.groupby("model"):
        ax.plot(g.batch_size, g.median_ms, "o-", label=name, color=colors[name])
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Configurations per batch",
        ylabel="Median latency including preprocessing (ms)",
    )
    ax.legend(ncol=2, fontsize=8)
    save(fig, "optimized_inference_latency")


def importance(colors):
    data = table("group_importance").pivot(index="feature", columns="model", values="mean")
    names = [PRIMARY, *CFG["references"]]
    data = data[names].sort_values(PRIMARY)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    y = np.arange(len(data))
    for i, name in enumerate(names):
        ax.barh(y + (i - 1) * 0.27, data[name], height=0.27, color=colors[name], label=name)
    ax.set_yticks(y, data.index)
    ax.set_xlabel("Validation MAE increase after permuting the group")
    ax.legend()
    save(fig, "group_importance")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.16,
            "axes.axisbelow": True,
        }
    )
    scores = table("model_comparison")
    colors = {k: plt.cm.tab20(i % 20) for i, k in enumerate(scores.model)}
    colors.update(
        {PRIMARY: BLUE},
        logistic_base="#c4642e",
        xgboost_opt="#64748b",
        catboost_opt="#8e4e89",
        lightgbm_opt="#208660",
        minus_interaction="#b91c1c",
    )
    search_plots(colors)
    comparisons(scores, colors)
    ablations(colors)
    diagnostics(colors)
    importance(colors)
