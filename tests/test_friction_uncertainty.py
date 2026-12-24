import numpy as np
import pytest

from slopeaware.friction.parameters import Band
from slopeaware.friction.uncertainty import sample_bands


@pytest.mark.parametrize("distribution", ["uniform", "triangular"])
def test_shared_draws(distribution):
    band = Band(0.3, 0.2, 0.4)
    bands = [band, band, Band(0.6, 0.4, 0.8), Band(), Band(0.2, 0.2, 0.2)]
    draws = sample_bands(bands, 10000, 42, distribution)
    np.testing.assert_equal(draws, sample_bands(bands, 10000, 42, distribution))
    assert not np.array_equal(draws[:, 0], sample_bands(bands, 10000, 7, distribution)[:, 0])
    np.testing.assert_equal(draws[:, 0], draws[:, 1])
    np.testing.assert_allclose(draws[:, 0] * 2, draws[:, 2])
    assert np.isnan(draws[:, 3]).all() and (draws[:, 4] == 0.2).all()
    assert 0.2 <= draws[:, 0].min() <= draws[:, 0].max() <= 0.4
    assert abs(draws[:, 0].mean() - 0.3) < 0.003


def test_uniform_reference():
    x = sample_bands([Band(0.30, 0.20, 0.40)], 10000)[:, 0]
    assert x.std(ddof=1) == pytest.approx(0.2 / np.sqrt(12), abs=0.002)
    np.testing.assert_allclose(np.percentile(x, [5, 50, 95]), [0.21, 0.30, 0.39], atol=0.004)
