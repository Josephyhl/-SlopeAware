import numpy as np
import pytest

from slopeaware.ml.dataset import validate_inputs
from slopeaware.ml.models import build, selection


def test_training_fit_only(matrix, cfg):
    x = matrix.iloc[:8].copy()
    x.iloc[0, x.columns.get_loc("speed_kmh")] = np.nan
    cols, dropped = selection(x)
    assert dropped["max_uphill_grade_pct"] == "constant"
    prep = build(cfg, "ridge_regression", cols)["preprocess"]
    a = prep.fit_transform(x)
    numeric = prep.named_transformers_["numeric"]
    assert numeric["median"].statistics_[0] == 20
    assert np.allclose(a[:, : len(numeric["scale"].mean_)].mean(axis=0), 0)
    saved = numeric["median"].statistics_.copy()
    other = matrix.iloc[8:].copy()
    other["vehicle_type"] = "unseen"
    other["speed_kmh"] = 1e6
    assert np.isfinite(prep.transform(other)).all()
    np.testing.assert_equal(numeric["median"].statistics_, saved)
    assert (
        "scale"
        not in build(cfg, "random_forest", cols)["preprocess"].transformers[0][1].named_steps
    )


def test_missing_and_curve(matrix):
    matrix["current_temperature_c"] = np.nan
    matrix.loc["s1", "min_turn_radius_m"] = np.inf
    x = validate_inputs(matrix)
    assert np.isnan(x.loc["s1", "min_turn_radius_m"])
    assert x.has_stop.sum() == 8 and x.has_curve.sum() == 8 and x.plow_age_available.sum() == 8
    assert selection(x)[1]["current_temperature_c"] == "entirely missing"
    x.loc["s0", "min_turn_radius_m"] = np.inf
    with pytest.raises(ValueError):
        validate_inputs(x)
