import numpy as np
import pytest

from slopeaware.ml.artifacts import save_model
from slopeaware.ml.inference import load_model
from slopeaware.ml.models import build, selection


def test_reload(tmp_path, cfg, matrix):
    pipeline = build(cfg, "linear_regression", selection(matrix)[0]).fit(
        matrix, np.arange(len(matrix))
    )
    path = tmp_path / "linear.joblib"
    save_model(pipeline, path)
    model = load_model(path)
    p = model.predict_batch(matrix)
    np.testing.assert_allclose(p.prediction_raw, pipeline.predict(matrix))
    assert p.prediction_clipped.between(0, 1).all() and p.prediction_raw.max() > 1
    row = matrix.iloc[1].to_dict()
    row["tire_type"] = "new tire"
    result = model.predict_route(row)
    assert "min_turn_radius_m" in result["missing_inputs"] and result["completeness"] < 1
    with pytest.raises(ValueError):
        model.predict_route(row | dict(speed_kmh="fast"))
    del row["has_stop"]
    with pytest.raises(ValueError):
        model.predict_route(row)
