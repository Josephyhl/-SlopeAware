from math import nan

import pandas as pd
import pytest

from slopeaware.dataset.features import SCHEMA, model_inputs
from slopeaware.dataset.generation import quality
from slopeaware.dataset.reporting import statistics
from slopeaware.dataset.validation import PRIMARY, distribution


@pytest.mark.parametrize(
    "name",
    [
        "weather_id",
        "mu_traction",
        "scenario_group",
        "route_exceedance_rate",
        "route_coverage_ratio",
        "route_wilson_low",
        "simulation_seed",
        "grade_family",
        "braking_distance_m",
    ],
)
def test_strict_features(name):
    frame = pd.DataFrame(columns=["scenario_id", *SCHEMA])
    assert "scenario_id" not in model_inputs(frame)
    frame[name] = 1
    with pytest.raises(ValueError):
        model_inputs(frame)


def test_label_policy():
    c = dict(minimum_coverage=0.9, minimum_evaluable=1800)
    assert quality(nan, 0, 0, c) == "unresolved"
    assert quality(0.2, 1800, 0.9, c) == "eligible"
    assert quality(0, 1799, 0.9, c) == "partial"
    assert quality(1, 1900, 0.85, c) == "partial"


def test_bins():
    r = distribution(pd.Series([0, 0.09, 0.1, 0.25, 0.5, 0.75, 0.9, 1, nan]))
    assert list(r["bins"].values()) == [1] * 9
    assert r["statistics"]["count"] == 8


def test_exploration_uses_only_eligible_train():
    x = pd.DataFrame([{k: i for k in SCHEMA} for i in range(5)])
    m = pd.DataFrame(
        dict(
            split=["train", "train", "train", "validation", "test"],
            quality=["eligible", "eligible", "partial", "eligible", "eligible"],
        )
    )
    y = pd.DataFrame({PRIMARY: [0.0, 1.0, 0.0, 0.0, 0.0]})
    corr = statistics(x, y, m)["training_correlations"]
    assert (corr.n == 2).all() and (corr.spearman == 1).all()
