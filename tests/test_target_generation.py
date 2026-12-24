from math import inf, isnan

import pandas as pd
import pytest

from slopeaware.risk.diagnostics import DEFAULT_FEATURES, FEATURE_ROLES, deployment_features
from slopeaware.risk.targets import precision, targets
from slopeaware.simulation.accessibility import fixture


@pytest.mark.parametrize("hits,n", [(0, 1), (1, 1), (0, 100), (100, 100), (20, 100)])
def test_wilson(hits, n):
    stats = precision(hits, n, n)
    assert 0 <= stats["wilson_low"] <= stats["rate"] <= stats["wilson_high"] <= 1
    if hits == 20:
        assert stats["wilson_low"] == pytest.approx(0.13337, abs=0.00001)
        assert stats["wilson_high"] == pytest.approx(0.28883, abs=0.00001)
        assert stats["mc_standard_error"] == pytest.approx(0.04)


def test_empty_denominator():
    assert precision(0, 0, 5)["not_applicable"]
    unknown = precision(0, 0, 5, 5)
    assert not unknown["not_applicable"] and unknown["coverage_ratio"] == 0
    assert isnan(unknown["rate"]) and isnan(unknown["wilson_low"])


def test_closed_feature_registry():
    inputs = {"speed_kmh": 20, "max_grade_pct": 12}
    private = FEATURE_ROLES["latent"] + FEATURE_ROLES["diagnostic"] + ("future_value", "new_field")
    assert DEFAULT_FEATURES.isdisjoint(private)
    assert deployment_features(inputs | dict.fromkeys(private, 1)) == inputs
    for key in private:
        with pytest.raises(ValueError):
            deployment_features(inputs, [key])


def test_csv_and_infinity(tmp_path):
    t = fixture("F")[1].trials
    t["max_combined_utilization"] = [0.2, inf, float("nan"), 0.4]
    path = tmp_path / "trials.csv"
    t.to_csv(path, index=False)
    loaded = pd.read_csv(path)
    assert loaded.max_combined_utilization.iloc[1] == inf
    assert isnan(loaded.max_combined_utilization.iloc[2])
    r, _ = targets(loaded)
    assert r["max_combined_utilization_finite_coverage"] == 0.5
    assert r["max_combined_utilization_infinite_fraction"] == 0.25
    assert r["expected_max_combined_utilization"] == pytest.approx(0.3)
