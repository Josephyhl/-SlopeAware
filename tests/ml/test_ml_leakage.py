import pandas as pd
import pytest

from slopeaware.ml.dataset import load, validate_inputs
from slopeaware.ml.models import selection


@pytest.mark.parametrize(
    "column",
    [
        "scenario_id",
        "split",
        "road_id",
        "design",
        "weather_id",
        "quality",
        "route_exceedance_rate",
        "mixed_surface_detected",
        "mu_traction",
        "simulation_seed",
        "route_wilson_low",
        "estimated_sampled_depth",
        "combined_utilization",
        "preset_mass_kg",
    ],
)
def test_prohibited(matrix, column):
    matrix[column] = 1
    with pytest.raises(ValueError):
        selection(matrix)
    with pytest.raises(ValueError):
        validate_inputs(matrix)


def test_cross_split_duplicate(folder):
    p = folder / "metadata.csv"
    t = pd.read_csv(p)
    t.loc[11, "weather_hash"] = t.weather_hash.iat[2]
    t.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Cross-split"):
        load(folder)


def test_mislabelled_eligibility(folder):
    p = folder / "metadata.csv"
    t = pd.read_csv(p)
    t.loc[0, "quality"] = "eligible"
    t.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Eligibility"):
        load(folder)
