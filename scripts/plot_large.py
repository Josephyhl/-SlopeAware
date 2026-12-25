from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.ml.large import config

CFG = config()
OUT = Path(CFG["results"])
FIG = Path(CFG["figures"])
COLORS = dict(A="#64748b", C="#c4642e", D="#21658a", enriched="#21658a", reference="#c4642e")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=250)
    plt.close(fig)


def configurations():
    data = pd.read_csv(OUT / "model_comparison.csv")
    cols = ["mae", "rmse", "high_mae", "p99_ae"]
    fig, axes = plt.subplots(2, len(cols), figsize=(14, 6), layout="constrained")
    models = list(dict.fromkeys(data.model))
    y = np.arange(len(models))
    for row, label in zip(axes, ("validation", "stress"), strict=True):
        part = data[data.data == label]
        for ax, col in zip(row, cols, strict=True):
            for i, (key, g) in enumerate(part.groupby("features")):
                g = g.set_index("model").loc[models]
                ax.barh(y + (i - 1) * 0.27, g[col], 0.27, color=COLORS[key], label=key)
            ax.set_yticks(y, models if ax is row[0] else [])
            ax.set_title(f"{label} • {col}", fontsize=9)
            ax.invert_yaxis()
    axes[0, 0].legend(title="Features", fontsize=7)
    save(fig, "feature_configurations")


def scaling():
    runs = pd.read_csv(OUT / "scaling_runs.csv")
    keys = ["validation_mae", "stress_mae", "ice_ordering", "ice_magnitude"]
    fig, axes = plt.subplots(1, len(keys), figsize=(15, 3.8), layout="constrained")
    for ax, key in zip(axes, keys, strict=True):
        for arm, g in runs.groupby("arm"):
            s = g.groupby("budget").agg(
                n=("configurations", "mean"), m=(key, "mean"), sd=(key, "std")
            )
            ax.errorbar(
                s.n, s.m, yerr=s.sd.fillna(0), fmt="o-", capsize=3, color=COLORS[arm], label=arm
            )
        ax.set(xlabel="Training configurations", title=key.replace("_", " "))
    axes[0].legend()
    save(fig, "scaling_and_sampling")


def spatial():
    data = pd.read_csv(OUT / "spatial_by_family.csv")
    data = data[data.non_ties > 0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, col in zip(axes, ["ordering", "magnitude_ratio"], strict=True):
        grid = data.pivot(index="model", columns="family", values=col)
        image = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=60, ha="right")
        ax.set_yticks(range(grid.shape[0]), grid.index if ax is axes[0] else [])
        for (i, j), v in np.ndenumerate(grid.to_numpy()):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(col.replace("_", " "))
    fig.colorbar(image, ax=axes)
    save(fig, "spatial_pairs")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False, "font.size": 9})
    configurations()
    scaling()
    spatial()
