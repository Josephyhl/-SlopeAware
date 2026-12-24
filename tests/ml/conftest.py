from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slopeaware.dataset.checkpoint import atomic, read
from slopeaware.dataset.features import SCHEMA, pilot_inputs
from slopeaware.dataset.schema import CATEGORIES
from slopeaware.dataset.validation import PRIMARY
from slopeaware.ml.dataset import COLUMNS, validate_inputs


@pytest.fixture
def cfg():
    config = read(Path(__file__).parents[2] / "configs/ml_baseline.json")
    config["workers"] = 1
    config["models"]["random_forest"]["n_estimators"] = 3
    config["models"]["xgboost"]["n_estimators"] = 4
    config["models"]["mlp"].update(hidden_layer_sizes=[4], max_iter=2, batch_size=8)
    return config


@pytest.fixture
def raw():
    x = pd.DataFrame(
        0.0, index=pd.Index([f"s{k}" for k in range(16)], name="scenario_id"), columns=list(SCHEMA)
    )
    for k in CATEGORIES:
        x[k] = ["a", "b"] * 8
    x["speed_kmh"] = np.arange(1, 17)
    x["is_straight"] = [0, 1] * 8
    x["min_turn_radius_m"] = [20.0, np.nan] * 8
    x["stop_sign_count"] = [0, 2] * 8
    x["avg_hours_since_plowing"] = [np.nan, 5] * 8
    x["vehicle_mass_kg"] = np.nan
    x["ground_clearance_mm"] = np.nan
    return x


@pytest.fixture
def matrix(raw):
    return validate_inputs(pilot_inputs(raw))


@pytest.fixture
def folder(tmp_path, raw):
    ids = raw.index
    splits = pd.DataFrame(index=ids)
    splits["parent_id"] = splits["road_id"] = [f"road{i // 2}" for i in range(16)]
    splits["split"] = ["train"] * 10 + ["validation"] * 4 + ["test"] * 2
    m = splits.copy()
    for key in ("geometry_id", "geometry_hash"):
        m[key] = m.parent_id
    for key in ("weather_id", "weather_hash", "physical_hash"):
        m[key] = ids
    m["quality"] = ["partial", "unresolved"] + ["eligible"] * 14
    d = pd.DataFrame(
        dict(
            route_evaluable_sample_count=[1799, 0] + [2000] * 14,
            route_coverage_ratio=[0.8995, 0] + [1] * 14,
            mixed_surface_detected=False,
        ),
        index=ids,
    )
    y = pd.DataFrame({PRIMARY: [0.3, np.nan] + [0, 1, 0.5, 0.2] * 3 + [99, 99]}, index=ids)
    for key, t in dict(metadata=m, features=raw, targets=y, splits=splits, diagnostics=d).items():
        t.iloc[:: -1 if key == "targets" else 1].to_csv(tmp_path / f"{key}.csv")
    atomic(tmp_path / "feature_eligibility.json", dict(default_columns=COLUMNS))
    return tmp_path
