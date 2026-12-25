import numpy as np
import pytest
from xgboost import XGBRegressor

from slopeaware.ml.calibration import calibration
from slopeaware.ml.objectives import Asymmetric, asymmetric_params, weights


@pytest.mark.parametrize("w", [1, 1.5, 2, 3, 5])
def test_derivatives(w):
    p = np.array([0.23, 0.75])
    y = np.array([0.65, 0.42])

    def loss(z):
        return np.where(z < y, w, 1) * (z - y) ** 2

    eps = 1e-4
    g, h = Asymmetric(w)(y, p)
    np.testing.assert_allclose(g, (loss(p + eps) - loss(p - eps)) / (2 * eps))
    np.testing.assert_allclose(h, (loss(p + eps) - 2 * loss(p) + loss(p - eps)) / eps**2, atol=1e-6)
    assert (h >= 0).all()


def test_reference():
    x = np.arange(90).reshape(30, 3)
    y = np.linspace(0, 1, 30)
    params = dict(
        n_estimators=8,
        max_depth=3,
        n_jobs=1,
        reg_alpha=0.1,
        reg_lambda=1,
        min_child_weight=2,
        gamma=0.01,
        base_score=0.5,
    )

    def fit(p):
        return XGBRegressor(**p).fit(x, y).predict(x)

    np.testing.assert_allclose(fit(params), fit(asymmetric_params(params, 1, 0.5)), atol=1e-6)
    assert np.all(
        (fit(params | dict(objective="reg:logistic")) >= 0)
        & (fit(params | dict(objective="reg:logistic")) <= 1)
    )


@pytest.mark.parametrize(
    "i,expected", list(enumerate(([1, 1, 1], [1, 1.5, 2], [1, 2, 3], [1, 2, 5], [1, 1, 3])))
)
def test_training_weights(i, expected):
    np.testing.assert_allclose(weights([0, 0.5, 1], f"W{i}"), expected / np.mean(expected))


def test_calibration():
    b = calibration([0, 0.2, 0.5, 1], [0, 0.1, 0.9, 1])
    assert b.n.tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert b.signed_error.iloc[9] == pytest.approx(0.2)
    assert np.isnan(b.mae.iloc[3])
