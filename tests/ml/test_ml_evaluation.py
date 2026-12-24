import numpy as np
import pandas as pd
import pytest

from slopeaware.ml.evaluation import grouped_bootstrap, metrics, regions, road_metrics


def test_errors():
    score = metrics([0, 1], [-0.1, 1.3])
    assert score["mae"] == pytest.approx(0.2)
    assert score["mae_pp"] == pytest.approx(20)
    assert score["mse"] == pytest.approx(0.05)
    assert score["r2"] == pytest.approx(0.8)
    assert score["below_zero_pct"] == score["above_one_pct"] == 50
    assert score["central_mae"] is None
    assert score["max_positive_deviation"] == pytest.approx(0.3)


def test_target_ranges():
    y = [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1]
    masks = regions(y)
    assert masks["central"].sum() == 5 and masks["intermediate"].sum() == 7
    assert masks["high"].sum() == 4
    assert np.all(np.stack(list(masks.values())[:8]).sum(axis=0) == 1)
    result = metrics([0.8] * 6, [0.6, 1] * 3)
    assert result["high_underestimation"] == pytest.approx(0.1)


def test_grouped_resampling():
    groups = ["a", "a", "a", "b"]
    frame = pd.DataFrame(dict(left=[0.0, 0.0, 0.0, 1.0], right=[0.1, 0.1, 0.1, 1.1]))
    result = grouped_bootstrap(frame, groups, 1000, 42)
    assert result.iloc[0].estimate == 0.25
    assert result.iloc[0].lower == 0 and result.iloc[0].upper == 1
    assert result.iloc[2].lower == pytest.approx(-0.1)
    assert result.iloc[2].upper == pytest.approx(-0.1)
    pd.testing.assert_frame_equal(result, grouped_bootstrap(frame, groups, 1000, 42))
    assert road_metrics(np.zeros(4), frame.left, groups).mae.mean() == 0.5


def test_small_experiment(folder, cfg):
    from sklearn.exceptions import ConvergenceWarning

    from slopeaware.dataset.checkpoint import atomic, read
    from slopeaware.ml.artifacts import trusted_path
    from slopeaware.ml.comparison import compare
    from slopeaware.ml.dataset import load
    from slopeaware.ml.importance import permutation
    from slopeaware.ml.inference import load_model
    from slopeaware.ml.training import train

    folder_cfg = folder / "feature_eligibility.json"
    atomic(folder_cfg, read(folder_cfg) | dict(excluded={}, redundancy=[]))
    atomic(folder / "manifest.json", dict(dataset="fixture", fingerprint="a", plan_hash="test"))
    path = folder / "metadata.csv"
    m = pd.read_csv(path)
    for k in (
        "vehicle_type",
        "drivetrain",
        "tire_type",
        "traction_device",
        "material",
        "weather_family",
        "maintenance",
    ):
        m[k] = "example"
    m["speed_kmh"] = 5
    m.to_csv(path, index=False)
    out = folder / "results"
    cfg.update(dataset=str(folder), artifacts=str(folder / "models"), results=str(out))
    with pytest.warns(ConvergenceWarning):
        train(cfg)
    before = trusted_path(cfg, "ridge_regression").stat().st_mtime_ns
    train(cfg, resume=True)
    assert trusted_path(cfg, "ridge_regression").stat().st_mtime_ns == before
    compare(cfg)
    preds = pd.read_csv(out / "validation_predictions.csv")
    assert set(preds.scenario_id) == {"s10", "s11", "s12", "s13"}
    assert len(preds) == 24
    groups = pd.read_csv(out / "subgroup_metrics.csv")
    assert groups.loc[groups.n < 5, "mae"].isna().all()
    assert len(groups[groups.n == 0]) > 0
    sample = load(folder)["validation"]
    model = load_model(trusted_path(cfg, "ridge_regression"))
    result = permutation(
        model.pipeline,
        sample.x,
        sample.y.to_numpy(),
        {"vehicle": ["speed_kmh", "vehicle_type"]},
        42,
        5,
    )
    assert result["columns"].iat[0] == 2
    assert result["sd"].iat[0] >= 0
