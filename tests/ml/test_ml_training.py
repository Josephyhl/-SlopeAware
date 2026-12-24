from contextlib import nullcontext

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from slopeaware.ml.models import TYPES, build, selection


@pytest.mark.parametrize("name", list(TYPES))
def test_fit(name, matrix, cfg):
    x = matrix.copy()
    x.loc["s2", "vehicle_type"] = np.nan
    y = np.linspace(0, 1, len(x))

    def fit():
        with pytest.warns(ConvergenceWarning) if name == "mlp" else nullcontext():
            model = build(cfg, name, selection(x)[0]).fit(x, y)
        return model.predict(x)

    p = fit()
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p, fit())
    if name == "dummy_regressor":
        np.testing.assert_allclose(p, 0.5)
