import numpy as np
import optuna
import pandas as pd
import pytest

from slopeaware.ml.cross_validation import BASE, Sample, folds, nested, sample
from slopeaware.ml.experiments import artifact, pareto, settings
from slopeaware.ml.learning_curves import extrapolate
from slopeaware.ml.optimization import baseline, config, parameters, pipeline, search


@pytest.fixture
def data(matrix):
    meta = pd.DataFrame(dict(parent_id=np.arange(16) // 2, split="train"), index=matrix.index)
    return Sample(matrix, pd.Series(np.linspace(0, 1, 16), index=matrix.index), meta)


def test_folds(data):
    assignments = folds(data, config())
    assert len(assignments) == 5
    for (a, b), (_, again) in zip(assignments, folds(data, config()), strict=True):
        np.testing.assert_array_equal(b, again)
        assert set(data.meta.parent_id.iloc[a]).isdisjoint(data.meta.parent_id.iloc[b])
    assert sorted(np.concatenate([b for _, b in assignments])) == list(range(16))


def test_no_validation_folds(data):
    data.meta.iloc[0, 1] = "validation"
    with pytest.raises(ValueError):
        folds(data, config())


def test_response_source(folder, monkeypatch):
    (folder / "targets.csv").unlink()
    monkeypatch.setitem(BASE, "results", folder)
    pd.DataFrame(
        dict(scenario_id=[f"s{i}" for i in range(2, 10)], actual=0.2, model="xgboost")
    ).to_csv(folder / "training_predictions.csv", index=False)
    assert len(sample(dict(dataset=folder), "train").y) == 8
    with pytest.raises(ValueError, match="Reserved"):
        sample({}, "test")


def test_fold_selection(data):
    a, b = folds(data, config())[0]
    data.x.loc[data.x.index[b], "total_distance_m"] = 100
    x = data.x.iloc[a]
    model = pipeline(config(), "xgboost", dict(n_estimators=2), x).fit(x, data.y.iloc[a])
    assert not any("total_distance" in k for k in model["preprocess"].get_feature_names_out())
    imputer = model["preprocess"].named_transformers_["numeric"]["median"]
    pos = list(imputer.feature_names_in_).index("speed_kmh")
    assert imputer.statistics_[pos] == x.speed_kmh.median()


def test_nested(data):
    before = set()
    for f, a in nested(data.meta.parent_id, 42, 1):
        assert before <= set(a)
        assert data.meta.iloc[a].parent_id.value_counts().eq(2).all()
        before = set(a)
    assert len(a) == 16


def test_resume(data, tmp_path):
    cfg = config()
    cfg.update(studies=tmp_path, workers=1, budgets={"xgboost": 1})
    cfg["ranges"]["xgboost"] = {"max_depth": ["int", 3, 8]}
    indices = folds(data, cfg)
    s = search(cfg, "xgboost", data, indices)
    again = search(cfg, "xgboost", data, indices)
    assert len(again.trials) == 1
    assert s.best_value == again.best_value
    assert len(again.best_trial.user_attrs["folds"]) == 5
    cfg["seed"] = 5
    with pytest.raises(ValueError, match="Incompatible"):
        search(cfg, "xgboost", data, indices)


def test_seeded_parameters():
    def draw():
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
        return parameters(study.ask(), config()["ranges"]["xgboost"])

    assert draw() == draw()


@pytest.mark.parametrize("bad", [("int", 4, 3), ("log", 0, 1), ("other", 0, 2)])
def test_bad_range(bad):
    with pytest.raises(ValueError):
        parameters(None, {"depth": bad})


def test_preserve_artifacts(data, tmp_path, monkeypatch):
    monkeypatch.setitem(BASE, "artifacts", str(tmp_path))
    with pytest.raises(ValueError, match="baselines"):
        artifact(config() | dict(artifacts=tmp_path), "xgboost", "xgboost", {}, data)


def test_pareto():
    frame = pd.DataFrame(dict(mae=[0.1, 0.2, 0.1, 0.3], high_underestimation=[0.2, 0.1, 0.3, 0.3]))
    assert pareto(frame) == [True, True, False, False]


def test_reload_and_reject_changed_response(data, tmp_path):
    cfg = config() | dict(artifacts=str(tmp_path), workers=1)

    def fit():
        return artifact(cfg, "tiny", "xgboost", dict(n_estimators=2), data)

    model, info = fit()
    cached, other = fit()
    assert info == other
    np.testing.assert_allclose(model.predict(data.x), cached.predict(data.x))
    data.y.iloc[0] = 0.5
    with pytest.raises(ValueError, match="changed"):
        fit()


def test_native_categories(data):
    data.x.loc["s1", "tire_type"] = np.nan
    model = pipeline(config() | dict(workers=1), "catboost", dict(iterations=2), data.x)
    model.fit(data.x, data.y)
    assert model["preprocess"].transform(data.x).loc["s1", "tire_type"] == "__missing__"
    assert np.isfinite(model.predict(data.x.assign(tire_type="novel"))).all()


def test_logistic_study(data):
    cfg = config() | dict(workers=1)
    assert baseline(cfg, "xgboost_logistic") == baseline(cfg, "xgboost")
    model = pipeline(cfg, "xgboost_logistic", dict(n_estimators=5), data.x)
    model.fit(data.x, data.y.to_numpy())
    assert model["model"].get_params()["objective"] == "reg:logistic"
    raw = model.predict(data.x)
    assert ((raw >= 0) & (raw <= 1)).all()


def test_reject_unregistered_feature(data):
    with pytest.raises(ValueError):
        pipeline(config(), "xgboost", {}, data.x, ["route_exceedance_rate"])


def test_primary_must_win_cv(tmp_path):
    cfg = config() | dict(results=str(tmp_path))
    rows = [dict(model=k, mae=0.05) for k, n in cfg["budgets"].items() for _ in range(n)]
    rows[0]["mae"] = 0.01
    pd.DataFrame(rows).to_csv(tmp_path / "cross_validation_results.csv", index=False)
    (tmp_path / "best_hyperparameters.json").write_text("{}")
    with pytest.raises(ValueError, match="selection"):
        settings(cfg | dict(primary="catboost"))
    assert settings(cfg | dict(primary=rows[0]["model"])) == {}


def test_extrapolate():
    n = np.array([600, 1200, 2400, 3600, 4800, 6000])
    records = pd.DataFrame(
        dict(repeat=0, fraction=n / 6000, configurations=n, mae=0.02 + 0.03 * (n / 6000) ** -0.6)
    )
    fit = extrapolate(records).iloc[0]
    assert fit.mae_x1 == pytest.approx(0.05, abs=1e-6)
    assert fit.mae_x10 == pytest.approx(0.02 + 0.03 * 10**-0.6, abs=1e-4)
