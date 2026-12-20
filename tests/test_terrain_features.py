import numpy as np
import pytest

from slopeaware.terrain.features import interval_grades, route_features, segment_features
from slopeaware.terrain.profile import RoadProfile


@pytest.mark.parametrize(
    "x,z",
    [
        ([0], [1]),
        ([0, 1], [1, 2, 3]),
        ([1, 2], [0, 1]),
        ([0, 0], [1, 2]),
        ([0, 2, 1], [1, 2, 3]),
        ([0, np.nan], [1, 2]),
        ([0, np.inf], [1, 2]),
        ([0, 1], [0, np.nan]),
        ([0, 1], [1, -np.inf]),
        ([[0, 1]], [1, 2]),
    ],
)
def test_invalid_profile(x, z):
    with pytest.raises(ValueError):
        RoadProfile(x, z)


@pytest.mark.parametrize("grade", [0, 5, -5])
def test_constant(grade):
    road = RoadProfile([0, 100], [10, 10 + grade])
    result = route_features(road)
    assert result["avg_grade_pct"] == grade
    assert result["max_uphill_grade_pct"] == max(grade, 0)
    assert result["max_downhill_grade_pct"] == max(-grade, 0)
    assert result["grade_std_pct"] == 0
    assert result["flat_distance_m"] == (100 if grade == 0 else 0)
    for width in (10, 30, 50):
        assert result[f"max_uphill_grade_{width}m_pct"] == pytest.approx(max(grade, 0))
        assert result[f"max_downhill_grade_{width}m_pct"] == pytest.approx(max(-grade, 0))


def test_numerical_reference():
    road = RoadProfile([0, 10, 20, 30, 40, 50], [100, 100.5, 101.3, 102.8, 104, 104.5])
    np.testing.assert_allclose(interval_grades(road), [5, 8, 15, 12, 5])
    expected = {
        "avg_grade_pct": 9,
        "max_uphill_grade_pct": 15,
        "max_downhill_grade_pct": 0,
        "elevation_gain_m": 4.5,
        "elevation_loss_m": 0,
        "steep_distance_m": 30,
        "max_continuous_steep_distance_m": 30,
    }
    for stats in (route_features(road), segment_features(road)[0]):
        for key, value in expected.items():
            assert stats[key] == pytest.approx(value)


def test_weighting_and_interpolation():
    road = RoadProfile([0, 10, 65], [0, 2, -3.5])
    first, last = segment_features(road)
    assert first["end_elevation_m"] == last["start_elevation_m"] == -2
    assert first["avg_grade_pct"] == pytest.approx(-4)
    assert first["avg_abs_grade_pct"] == pytest.approx(12)
    assert first["grade_std_pct"] == pytest.approx(12)
    assert last["length_m"] == 15
    assert last["elevation_loss_m"] == pytest.approx(1.5)
    assert route_features(road)["max_continuous_steep_distance_m"] == 65


def test_window_ending_at_shifted_knot():
    road = RoadProfile([0, 8, 13, 20], [0, 0.4, 1.4, 0])
    result = route_features(road)
    # The best 10 m window starts at 3 m, between samples.
    assert result["max_uphill_grade_10m_pct"] == pytest.approx(12.5)
    assert result["max_downhill_grade_10m_pct"] == pytest.approx(8)
    for width in (30, 50):
        for direction in ("uphill", "downhill"):
            assert np.isnan(result[f"max_{direction}_grade_{width}m_pct"])


def test_comparison():
    a = route_features(RoadProfile([0, 100], [0, 5]))
    b = route_features(RoadProfile([0, 75, 100], [0, 0, 5]))
    for key in ("avg_grade_pct", "elevation_gain_m"):
        assert a[key] == b[key] == 5
    assert b["max_uphill_grade_30m_pct"] == pytest.approx(500 / 30)
    assert b["max_uphill_grade_50m_pct"] == 10
    assert b["steep_distance_m"] == 25
    assert b["grade_std_pct"] == pytest.approx(np.sqrt(75))


def test_route_and_reversal_invariants():
    road = RoadProfile([0, 12, 37, 81, 90, 116], [50, 50, 55, 50, 50, 51])
    reverse = RoadProfile(116 - road.distance_m[::-1], road.elevation_m[::-1])
    forward, back = map(route_features, (road, reverse))
    parts = segment_features(road)
    for key in ("length_m", "elevation_gain_m", "elevation_loss_m", "steep_distance_m"):
        total = forward["total_distance_m" if key == "length_m" else key]
        assert sum(p[key] for p in parts) == pytest.approx(total)
    assert (
        forward["elevation_gain_m"] - forward["elevation_loss_m"]
        == forward["net_elevation_change_m"]
    )
    assert sum(forward[f"{k}_distance_m"] for k in ("uphill", "downhill", "flat")) == 116
    assert forward["steep_distance_m"] == forward["max_continuous_steep_distance_m"] == 69
    assert forward["steep_distance_ratio"] == pytest.approx(69 / 116)
    assert forward["uphill_distance_m"] == back["downhill_distance_m"]
    assert forward["elevation_gain_m"] == back["elevation_loss_m"]
    for suffix in ("", "_10m", "_30m", "_50m"):
        assert forward[f"max_uphill_grade{suffix}_pct"] == pytest.approx(
            back[f"max_downhill_grade{suffix}_pct"]
        )
    for key in ("avg_abs_grade_pct", "grade_std_pct", "steep_distance_m"):
        assert forward[key] == pytest.approx(back[key])


def test_tolerances():
    road = RoadProfile([0, 10, 20], [0, 0.001, 0.501])
    result = route_features(road, flat_tolerance_pct=0.02, steep_threshold_pct=5)
    assert result["flat_distance_m"] == result["steep_distance_m"] == 10
    with pytest.raises(ValueError):
        segment_features(road, segment_length_m=0)
    with pytest.raises(ValueError):
        route_features(road, steep_threshold_pct=-1)
    with pytest.raises(ValueError):
        route_features(road, flat_tolerance_pct=np.nan)
