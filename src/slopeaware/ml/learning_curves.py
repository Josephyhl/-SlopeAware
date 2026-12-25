from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from slopeaware.dataset.checkpoint import atomic
from slopeaware.dataset.configuration import digest

from .cross_validation import Sample, nested, sample
from .experiments import evaluate, settings
from .optimization import pipeline


def run(cfg):
    kind = cfg["primary"]
    params = settings(cfg)[kind]
    data = sample(cfg, "train")
    val = sample(cfg, "validation")
    folder = Path(cfg["results"])
    path = folder / "curve_runs.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    signature = digest([kind, params, cfg["seed"], data.x.index.tolist(), val.x.index.tolist()])
    if any(r["signature"] != signature for r in records):
        raise ValueError("Incompatible learning curve checkpoint")
    done = {(r["repeat"], r["fraction"]) for r in records}
    for repeat in range(5):
        for f, idx in nested(data.meta.parent_id, cfg["seed"], repeat):
            if (repeat, f) in done:
                continue
            train = Sample(data.x.iloc[idx], data.y.iloc[idx], data.meta.iloc[idx])
            model = pipeline(cfg, kind, params, train.x)
            start = perf_counter()
            model.fit(train.x, train.y.to_numpy())
            elapsed = perf_counter() - start
            score, _ = evaluate(model, train, val)
            records.append(
                dict(
                    signature=signature,
                    repeat=repeat,
                    fraction=f,
                    roads=train.meta.parent_id.nunique(),
                    configurations=len(idx),
                    seconds=elapsed,
                    **score,
                )
            )
            atomic(path, pd.DataFrame(records))
            print(f"Learning curves {len(records)}/30", flush=True)
    g = pd.DataFrame(records).groupby("fraction")
    fields = ["roads", "configurations", "mae", "rmse", "r2", "high_mae", "seconds"]
    frame = g[fields].mean()
    frame["sd"] = g.mae.std(ddof=0)
    atomic(folder / "learning_curves.csv", frame.reset_index())
    atomic(folder / "learning_curve_fit.csv", extrapolate(pd.DataFrame(records)))


def extrapolate(records, scales=(1, 2, 5, 10)):
    # Saturating power law in training size relative to the full training split.
    def law(r, floor, gain, exponent):
        return floor + gain * r**-exponent

    rows = []
    for repeat, g in records.groupby("repeat"):
        r = g.configurations.to_numpy(float) / g.configurations.max()
        p, _ = curve_fit(law, r, g.mae, p0=(0.02, 0.02, 0.5), bounds=(0, [1, 1, 3]))
        last = g.sort_values("fraction").tail(2)
        rows.append(
            dict(
                repeat=repeat,
                floor=p[0],
                gain=p[1],
                exponent=p[2],
                local_slope=float(np.polyfit(np.log(last.configurations), np.log(last.mae), 1)[0]),
                **{f"mae_x{k}": law(k, *p) for k in scales},
            )
        )
    return pd.DataFrame(rows)
