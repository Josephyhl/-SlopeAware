import numpy as np
import pytest

from slopeaware.simulation.roads import ROAD_TYPES, generate_road
from slopeaware.terrain.features import interval_grades


@pytest.mark.parametrize("kind", ROAD_TYPES)
def test_endpoint_and_bounds(kind):
    road = generate_road(kind, road_length_m=103, sampling_interval_m=10)
    assert road.elevation_m[0] == 300
    assert road.distance_m[-1] == 103
    assert np.all(np.diff(road.distance_m) <= 10)
    assert np.max(abs(interval_grades(road))) <= 20 + 1e-10


def test_mountain_seed_and_correlation():
    def sample(seed):
        return interval_grades(
            generate_road(
                "mixed_mountain_road", random_seed=seed, minimum_grade_pct=-4, maximum_grade_pct=9
            )
        )

    grades = sample(42)
    np.testing.assert_array_equal(grades, sample(42))
    assert not np.allclose(grades, sample(43))
    assert grades.min() >= -4 and grades.max() <= 9
    assert np.max(abs(np.diff(grades))) <= 1.3 + 1e-10


def test_exact_breakpoints():
    road = generate_road("custom", road_length_m=100, segments=[(75, 0), (25, 20)])
    assert 75 in road.distance_m
    np.testing.assert_allclose(road.elevation_m, 300 + np.maximum(road.distance_m - 75, 0) * 0.2)


@pytest.mark.parametrize("kind", ["short_steep_climb", "sustained_steep_climb"])
def test_configured_climb(kind):
    road = generate_road(kind, segment_length_m=35, grade_pct=12)
    np.testing.assert_allclose(road.elevation_m[-1], 304.2)
    assert {482.5, 517.5} <= set(road.distance_m)


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        ("unknown", {}),
        ("flat", {"road_length_m": 0}),
        ("flat", {"sampling_interval_m": -2}),
        ("flat", {"initial_elevation_m": np.nan}),
        ("flat", {"maximum_grade_pct": np.inf}),
        ("mixed_mountain_road", {"minimum_grade_pct": 21}),
        ("constant_uphill", {"grade_pct": 21}),
        ("short_steep_climb", {"segment_length_m": 1001}),
        ("custom", {"segments": [(75, 5)]}),
        ("custom", {"segments": [(-1, 5), (1001, 0)]}),
    ],
)
def test_invalid_settings(kind, kwargs):
    with pytest.raises(ValueError):
        generate_road(kind, **kwargs)


def test_decimal_grid_does_not_split_transition():
    road = generate_road(
        "custom", road_length_m=1, sampling_interval_m=0.1, segments=[(0.3, 5), (0.7, -5)]
    )
    assert road.distance_m[3] == 0.3
    np.testing.assert_allclose(interval_grades(road), [5] * 3 + [-5] * 7)
