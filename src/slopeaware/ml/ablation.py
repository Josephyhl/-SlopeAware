from pathlib import Path

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic

from .cross_validation import sample
from .dataset import COLUMNS, GROUPS
from .evaluation import grouped_bootstrap
from .experiments import artifact, evaluate, settings

ORDER = ["weather", "terrain", "geometry", "attributes", "vehicle", "surface", "interaction"]
MAINTENANCE = {
    "winter_maintained_ratio",
    "plowed_ratio",
    "unknown_plowing_ratio",
    "salted_ratio",
    "sanded_ratio",
    "maintenance_observation_coverage_ratio",
    "avg_hours_since_plowing",
    "plow_age_available",
    "plowing_unknown",
    "snowfall_since_plowing_cm",
    "steep_unplowed_distance_m",
    "steep_curve_unplowed_distance_m",
}


def designs():
    def use(groups):
        return [k for k in COLUMNS if GROUPS[k] in groups]

    incremental = {f"M{i}": use(ORDER[:i]) for i in range(1, 8)}
    leave = {"minus_" + g: use(set(ORDER) - {g}) for g in ORDER}
    deployed = dict(
        D1=leave["minus_surface"],
        D2=COLUMNS,
        D3=[k for k in leave["minus_surface"] if k not in MAINTENANCE],
        D4=leave["minus_interaction"],
        D5=[
            "speed_kmh",
            "max_uphill_grade_pct",
            "max_downhill_grade_pct",
            "max_abs_curvature_per_m",
            "snowfall_last_6h_cm",
            "current_temperature_c",
            "tire_type",
            "drivetrain",
            "asphalt_ratio",
            "dirt_ratio",
            "gravel_ratio",
        ],
    )
    return incremental, leave, deployed


def run(cfg):
    kind = cfg["primary"]
    params = settings(cfg)[kind]
    train = sample(cfg, "train")
    val = sample(cfg, "validation")
    out = Path(cfg["results"])
    cache = {}
    errors = {}
    for title, variants in zip(
        ("incremental_ablation", "leave_one_group_out", "deployment_ablation"),
        designs(),
        strict=True,
    ):
        rows = []
        for key, cols in variants.items():
            code = tuple(cols)
            if code not in cache:
                name = kind + "_opt" if cols == COLUMNS else key
                model, info = artifact(cfg, name, kind, params, train, cols)
                score, raw = evaluate(model, train, val)
                cache[code] = (
                    dict(
                        artifact=name,
                        requested=len(cols),
                        features=len(info["spec"]["features"]),
                        seconds=info["training_seconds"],
                        **score,
                    ),
                    abs(val.y.to_numpy() - np.clip(raw, 0, 1)),
                )
            metrics, errors[key] = cache[code]
            rows.append(dict(variant=key, **metrics))
            print(key, metrics["features"], round(metrics["mae"], 6), flush=True)
        frame = pd.DataFrame(rows)
        if title == "incremental_ablation":
            frame["mae_change"] = frame.mae.diff()
        else:
            frame["mae_change"] = frame.mae - errors["M7"].mean()
        if title == "leave_one_group_out":
            boot = grouped_bootstrap(
                pd.DataFrame({k: errors[k] for k in [*variants, "M7"]}),
                val.meta.parent_id,
                cfg["bootstrap"],
                cfg["seed"],
            )
            paired = boot[boot.minus == "M7"].set_index("model")
            frame = frame.join(paired[["lower", "upper"]], on="variant")
            atomic(out / "ablation_bootstrap.csv", boot)
        atomic(out / (title + ".csv"), frame)
