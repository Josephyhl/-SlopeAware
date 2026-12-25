from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.ml.surface import config

CFG = config()
OUT = Path(CFG["results"])
FIG = Path(CFG["figures"])
LABELS = dict(A="Existing", B="+ spatial surface", C="− weather", D="+ spatial − weather")
COLORS = dict(A="#64748b", B="#21658a", C="#c4642e", D="#208660")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=250)
    plt.close(fig)


def configurations():
    data = pd.read_csv(OUT / "feature_configuration_comparison.csv")
    cols = ["mae", "rmse", "high_mae", "p99_ae"]
    fig, axes = plt.subplots(1, len(cols), figsize=(14, 3.8), layout="constrained")
    models = list(dict.fromkeys(data.model))
    y = np.arange(len(models))
    for ax, col in zip(axes, cols, strict=True):
        for i, (key, g) in enumerate(data.groupby("features")):
            g = g.set_index("model").loc[models]
            ax.barh(y + (i - 1.5) * 0.2, g[col], 0.2, color=COLORS[key], label=LABELS[key])
        ax.set_yticks(y, models if ax is axes[0] else [])
        ax.set_xlabel(col.replace("_", " ").replace("mae", "MAE").replace("rmse", "RMSE"))
        ax.invert_yaxis()
    axes[0].legend(fontsize=7)
    fig.suptitle("Reference validation • four feature configurations")
    save(fig, "feature_configurations")


def spatial():
    data = pd.read_csv(OUT / "spatial_by_factor.csv")
    data = data[data.non_ties > 0]
    grid = data.pivot(index="model", columns="factor", values="ordering")
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    image = ax.imshow(grid, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=60, ha="right")
    ax.set_yticks(range(grid.shape[0]), grid.index)
    for (i, j), v in np.ndenumerate(grid.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(image, label="Ordering accuracy • non-tied pairs")
    save(fig, "spatial_ordering")


def errors():
    data = pd.read_csv(OUT / "high_error_examples.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, key in zip(axes, "BCD", strict=True):
        ax.scatter(data.error_A, data["error_" + key], s=14, color=COLORS[key])
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(xlabel="Absolute error • existing features", title=LABELS[key])
    axes[0].set_ylabel("Absolute error • alternative configuration")
    save(fig, "high_error_examples")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False, "font.size": 9})
    configurations()
    spatial()
    errors()
