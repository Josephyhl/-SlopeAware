from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from slopeaware.dataset.checkpoint import atomic
from slopeaware.ml.artifacts import save_model
from slopeaware.ml.evaluation import grouped_bootstrap
from slopeaware.ml.final import (
    calibration,
    config,
    freeze,
    intervals,
    isolation,
    load_release,
    load_test,
)

ROOT = Path(__file__).parents[2]


def meta(n=12):
    roads = np.repeat(np.arange(n // 2), 2)
    split = np.where(roads < 2, "test", np.where(roads < 4, "validation", "train"))
    return pd.DataFrame(
        dict(
            scenario_id=[f"s{i}" for i in range(n)],
            split=split,
            road_id=roads,
            parent_id=roads,
            geometry_id=roads,
            geometry_hash=roads,
            weather_id=roads,
            weather_hash=roads,
            physical_hash=np.arange(n),
        )
    )


@pytest.fixture
def setup(tmp_path):
    data, stress, art, src = (tmp_path / k for k in ("data", "stress", "art", "src"))
    for d in (data, stress, art, src):
        d.mkdir()
    meta().to_csv(data / "metadata.csv", index=False)
    (stress / "metadata.csv").write_text("scenario_id\n")
    atomic(
        data / "manifest.json",
        dict(fingerprint="f", plan_hash="p", feature_version="7C", target_version="t"),
    )
    info = save_model(DummyRegressor().fit([[0]], [0.5]), art / "m_D.joblib")
    spec = dict(kind="xgboost", parameters={}, features=["a"], training_rows="r")
    atomic(art / "model_manifest.json", {"m_D": info | dict(spec=spec)})
    pd.DataFrame(
        [dict(model="m", features="D", data="validation", mae=0.1, rmse=0.2, r2=0.9, high_mae=0.1)]
    ).to_csv(src / "model_comparison.csv", index=False)
    return dict(
        dataset=str(data),
        stress=str(stress),
        artifacts=str(art),
        source=str(src),
        results=str(tmp_path / "out"),
        selected="m_D",
        names=["m"],
        configurations=["D"],
    )


def test_test_labels_need_a_freeze(setup):
    with pytest.raises(ValueError, match="Freeze"):
        load_test(setup)
    record = freeze(setup)
    assert record["models"]["m_D"]["validation"]["mae"] == 0.1
    assert record["isolation"] == dict.fromkeys(
        ("parent_id", "geometry_hash", "weather_hash", "physical_hash"), 0
    )
    assert freeze(setup)["created"] == record["created"]


def test_freeze_detects_changed_models_and_data(setup):
    freeze(setup)
    path = Path(setup["artifacts"]) / "m_D.joblib"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed"):
        freeze(setup)


def test_isolation_rejects_shared_groups():
    m = meta()
    m.loc[0, "physical_hash"] = m.physical_hash.iloc[-1]
    with pytest.raises(ValueError, match="overlap"):
        isolation(m)


def test_grouped_intervals_are_reproducible_and_paired():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 300)
    parents = np.repeat(np.arange(60), 5)
    preds = dict(good=np.clip(y + rng.normal(0, 0.02, 300), 0, 1), bad=rng.uniform(0, 1, 300))
    a = intervals(y, preds, parents, 200, 7)
    pd.testing.assert_frame_equal(a, intervals(y, preds, parents, 200, 7))
    mae = a[a.metric == "mae"].set_index("model")
    for name, p in preds.items():
        assert mae.lower[name] <= abs(p - y).mean() <= mae.upper[name]
    errors = pd.DataFrame({k: abs(v - y) for k, v in preds.items()})
    diff = grouped_bootstrap(errors, parents, 200, 7).query("minus == 'bad'").iloc[0]
    assert diff.upper < 0 and diff.roads == 60


def test_calibration_bins_cover_every_prediction():
    p = np.array([0, 0.05, 0.1, 0.55, 0.999, 1])
    table = calibration(p, dict(m=p))
    assert table.n.sum() == len(p) and len(table) == 10
    assert np.allclose(table.dropna().gap, 0)


def test_frozen_release_loads_only_when_intact(tmp_path):
    model = DummyRegressor().fit([[0], [1]], [0.2, 0.4])
    info = save_model(model, tmp_path / "model.joblib")
    (tmp_path / "checksums.sha256").write_text(f"{info['sha256']}  model.joblib\n")
    x = np.zeros((3, 1))
    first = load_release(tmp_path).pipeline.predict(x)
    np.testing.assert_array_equal(first, load_release(tmp_path).pipeline.predict(x))
    (tmp_path / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        load_release(tmp_path)


@pytest.mark.skipif(
    not all(
        (ROOT / p).exists()
        for p in (
            "artifacts/releases/v1.0/model.joblib",
            "data/datasets/large_v1/labels_validation.csv",
            "data/experiments/ml_large_v1/validation_predictions.csv",
        )
    ),
    reason="local release and data not present",
)
def test_released_model_reproduces_recorded_predictions(monkeypatch):
    monkeypatch.chdir(ROOT)
    from slopeaware.ml.large import load_split

    cfg = config()
    val = load_split(cfg["dataset"], "validation")
    stored = pd.read_csv(Path(cfg["source"]) / "validation_predictions.csv", index_col=0)
    p = load_release(cfg["release"]).predict_batch(val.x).prediction_clipped
    np.testing.assert_allclose(p, stored.loc[val.x.index, cfg["selected"]], atol=1e-7)
