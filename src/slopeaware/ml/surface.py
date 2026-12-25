"""Phase 7B.3: spatial surface features evaluated with the Phase 7B.2 settings."""

from pathlib import Path

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, now, read
from slopeaware.dataset.features import pilot_inputs
from slopeaware.simulation.geometry import generate_geometry
from slopeaware.simulation.roads import generate_road

from .artifacts import snapshot
from .cross_validation import sample
from .dataset import COLUMNS, GROUPS, SPATIAL, validate_inputs
from .evaluation import grouped_bootstrap
from .experiments import artifact, evaluate, settings
from .optimization import baseline
from .spatial import cases, controls, differences


def config():
    return read(Path("configs/ml_optimization.json")) | read(Path("configs/ml_surface.json"))


def designs():
    weather = {k for k in COLUMNS if GROUPS[k] == "weather"}
    full = [*COLUMNS, *SPATIAL]
    return dict(
        A=COLUMNS,
        B=full,
        C=[k for k in COLUMNS if k not in weather],
        D=[k for k in full if k not in weather],
    )


def models(cfg):
    best = settings(cfg | dict(results=cfg["optimization"]))
    return {
        cfg["primary"] + "_opt": (cfg["primary"], best[cfg["primary"]]),
        "logistic_base": ("xgboost", baseline(cfg, "xgboost") | dict(objective="reg:logistic")),
        "xgboost_opt": ("xgboost", best["xgboost"]),
    }


def extended():
    straight = generate_geometry("straight", road_length_m=200, sampling_interval_m=1)
    flat = generate_road("flat", road_length_m=200, sampling_interval_m=200)

    def climb(grade):
        segments = [(85, 0), (30, grade), (85, 0)]
        return generate_road(
            "custom", road_length_m=200, sampling_interval_m=200, segments=segments
        )

    def bend(radius):
        return generate_geometry(
            "sharp_curve",
            road_length_m=200,
            sampling_interval_m=1,
            turn_radius_m=radius,
            turn_angle_deg=np.rad2deg(30 / radius),
            extra_samples_m=(20, 50, 85, 115),
        )

    # Every patch is 30 m long, at 85-115 m (aligned) or 20-50 m (separate).
    variants = []
    for grade in (10, 15):
        variants += [
            ("ice_uphill", grade, "ice", (straight, climb(grade)), ()),
            ("ice_downhill", grade, "ice", (straight, climb(-grade)), ()),
            ("ice_stop", grade, "ice", (straight, climb(grade)), (25, 90)),
        ]
    for radius in (30, 45):
        variants += [
            ("ice_curve", radius, "ice", (bend(radius), flat), ()),
            ("snow_curve", radius, "unplowed", (bend(radius), climb(12)), ()),
        ]
    for i, (name, value, kind, road, stops) in enumerate(variants):
        yield f"{name}_{value}", 720000 + 1000 * i, dict(factor=kind, road=road, stops=stops)


def pair_inputs(cfg):
    rows = controls(cfg, [*cases(), *extended()])
    base = validate_inputs(pilot_inputs(rows.drop(columns=["pair", "factor", "aligned", "actual"])))
    x = validate_inputs(base.join(rows[list(SPATIAL)].astype(float)), SPATIAL)
    held = [k for k in x if GROUPS[k] not in ("interaction", "spatial_surface")]
    side = rows.aligned.to_numpy()
    left = x.loc[side, held].set_axis(rows.pair[side])
    right = x.loc[~side, held].set_axis(rows.pair[~side]).loc[left.index]
    pd.testing.assert_frame_equal(left, right, check_exact=False, atol=1e-9, rtol=1e-9)
    return rows, x


def pairs(cfg, fitted, inputs=None):
    rows, x = inputs or pair_inputs(cfg)
    side = rows.aligned.to_numpy()
    a = rows[side].set_index("pair")
    b = rows[~side].set_index("pair").loc[a.index]
    frames = []
    for name, model in fitted.items():
        p = pd.Series(np.clip(model.predict(x), 0, 1), index=rows.index)
        pa, pb = p[side].set_axis(a.index), p[~side].set_axis(a.index)
        frames.append(
            a[["factor", "speed_kmh", "tire_type"]]
            .assign(
                model=name,
                family=a.factor.str.replace(r"_\d+$", "", regex=True),
                original=a.factor.isin([c[0] for c in cases()]),
                actual_aligned=a.actual,
                actual_separate=b.actual,
                pred_aligned=pa,
                pred_separate=pb,
                **differences(a.actual - b.actual, pa - pb),
            )
            .reset_index()
        )
    table = pd.concat(frames, ignore_index=True)
    table["predicted_tie"] = table.predicted_tie & table.ordered.notna()
    return table


def summarize(table, keys):
    return (
        table.groupby(keys)
        .agg(
            n=("pair", "size"),
            non_ties=("ordered", "count"),
            ordering=("ordered", "mean"),
            predicted_ties=("predicted_tie", "sum"),
            difference_mae=("difference_ae", "mean"),
            simulated_difference=("target_difference", "mean"),
            predicted_difference=("predicted_difference", "mean"),
        )
        .assign(magnitude_ratio=lambda t: t.predicted_difference / t.simulated_difference)
        .reset_index()
    )


def run(cfg):
    out = Path(cfg["results"])
    train, val = sample(cfg, "train"), sample(cfg, "validation")
    previous = pd.read_csv(Path(cfg["optimization"]) / "validation_predictions.csv")
    rows, preds, fitted = [], {}, {}
    for model, (kind, params) in models(cfg).items():
        for key, columns in designs().items():
            name = f"{model}_{key}"
            m, info = artifact(cfg, name, kind, params, train, columns)
            score, raw = evaluate(m, train, val)
            p = np.clip(raw, 0, 1)
            if key == "A":
                old = previous[previous.model == model].set_index("scenario_id").bounded
                np.testing.assert_allclose(p, old.loc[val.x.index], atol=1e-6)
            e = abs(p - val.y.to_numpy())
            rows.append(
                dict(
                    model=model,
                    features=key,
                    inputs=len(info["spec"]["features"]),
                    p99_ae=np.quantile(e, 0.99),
                    errors_ge_025=int((e >= 0.25).sum()),
                    **score,
                )
            )
            preds[name], fitted[name] = p, m
            print(name, round(score["mae"], 6), flush=True)
    snapshot(Path(cfg["artifacts"]))
    frame = pd.DataFrame(rows)
    atomic(out / "feature_configuration_comparison.csv", frame)
    pred = pd.DataFrame(preds, index=val.x.index)
    atomic(out / "validation_predictions.csv", pred.assign(actual=val.y).reset_index())
    error = pred.sub(val.y, axis=0).abs()
    boot = grouped_bootstrap(error, val.meta.parent_id, cfg["bootstrap"], cfg["seed"])
    same = boot.model.str[:-2] == boot.minus.str[:-2]
    atomic(out / "bootstrap_intervals.csv", boot[(boot.minus == "") | same])
    atomic(out / "high_error_examples.csv", high_errors(cfg, val, pred))
    table = pairs(cfg, fitted)
    atomic(out / "spatial_pair_evaluation.csv", table)
    atomic(out / "spatial_by_factor.csv", summarize(table, ["model", "family", "factor"]))
    atomic(out / "spatial_by_family.csv", summarize(table, ["model", "family", "original"]))
    atomic(out / "spatial_by_speed.csv", summarize(table, ["model", "original", "speed_kmh"]))
    atomic(
        out / "experiment_manifest.json",
        dict(
            created=now(),
            config=cfg,
            designs={k: len(v) for k, v in designs().items()},
            models=list(models(cfg)),
            training=len(train.y),
            validation=len(val.y),
            selection="Phase 7B.2 grouped CV settings, no new search",
            reconstruction=read(Path(cfg["surface_features"]) / "reconstruction.json"),
        ),
    )


def high_errors(cfg, val, pred, n=30):
    primary = cfg["primary"] + "_opt"
    error = pred.sub(val.y, axis=0).abs()
    worst = error[primary + "_A"].nlargest(n).index
    # The rows where the tuned model loses most to logistic_base drive its RMSE gap.
    gap = (error[primary + "_A"] - error["logistic_base_A"]).nlargest(20).index
    keep = ["estimated_icy_ratio", "estimated_snow_covered_ratio", "steep_distance_m"]
    keep += ["steep_ice_distance_m", "steep_snow_distance_m", "speed_kmh"]
    frame = val.x.loc[worst.union(gap), keep].join(val.meta[["weather_family", "parent_id"]])
    frame["actual"] = val.y
    frame["set"] = np.where(frame.index.isin(worst), "top_error", "")
    frame.loc[frame.index.isin(gap), "set"] += "|rmse_gap"
    for k in "ABCD":
        frame["error_" + k] = error[f"{primary}_{k}"]
        frame["pred_" + k] = pred[f"{primary}_{k}"]
    frame["logistic_base_error_A"] = error["logistic_base_A"]
    return frame.reset_index()
