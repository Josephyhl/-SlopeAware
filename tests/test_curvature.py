import numpy as np
import pytest

from slopeaware.simulation.geometry import generate_geometry
from slopeaware.terrain.curvature import (
    geometry_route_features,
    geometry_segment_features,
    point_curvature,
)
from slopeaware.terrain.features import route_features, segment_features
from slopeaware.terrain.geometry import RoadGeometry
from slopeaware.terrain.profile import RoadProfile


@pytest.mark.parametrize("radius", [25, 50, 100])
@pytest.mark.parametrize("sign", [1, -1])
def test_irregular_quarter_circle(radius, sign):
    theta = np.array([0, 0.03, 0.25, 0.72, 1.2, np.pi / 2])
    road = RoadGeometry(radius * theta, radius * np.sin(theta), sign * radius * (1 - np.cos(theta)))
    np.testing.assert_allclose(point_curvature(road), sign / radius, atol=1e-13, rtol=0)
    result = geometry_route_features(road)
    assert result["net_heading_change_deg"] == pytest.approx(sign * 90)
    assert result["sinuosity"] == pytest.approx(np.pi / (2 * np.sqrt(2)))
    assert result["sharp_turn_count"] == int(radius <= 50)
    if radius == 50:
        assert result["sharp_curve_distance_m"] == pytest.approx(78.539816, abs=1e-6)


def test_straight():
    road = generate_geometry("straight", road_length_m=200, initial_heading_deg=37)
    result = geometry_route_features(road, RoadProfile([0, 200], [0, 0]))
    assert result["sinuosity"] == pytest.approx(1)
    assert result["total_turning_angle_deg"] == result["sharp_curve_distance_m"] == 0
    assert result["max_abs_curvature_per_m"] == 0
    assert np.isinf(result["min_turn_radius_m"])
    assert np.isnan(result["max_grade_on_sharp_curve_pct"])
    assert np.isnan(result["max_curvature_on_steep_grade_per_m"])


def test_degeneracy_and_small_curvature():
    np.testing.assert_array_equal(point_curvature(RoadGeometry([0, 1], [0, 1], [0, 0])), [0, 0])
    with pytest.raises(ValueError):
        point_curvature(RoadGeometry([0, 1, 2], [0, 1, 0], [0, 0, 0]))
    almost = RoadGeometry([0, 1, 2], [0, 1, 2], [0, 1e-16, 0])
    assert not point_curvature(almost).any()
    gentle = RoadGeometry([0, 1, 2], [0, 1, 2], [0, 0, 1e-9])
    np.testing.assert_allclose(point_curvature(gentle), 1e-9)


def test_wrapping_and_closed_loop():
    arc = generate_geometry("hairpin_turn", road_length_m=25 * np.pi, initial_heading_deg=170)
    result = geometry_route_features(arc)
    assert result["total_turning_angle_deg"] == pytest.approx(180)
    assert result["left_turn_count"] == result["sharp_turn_count"] == 1
    loop = generate_geometry("hairpin_turn", road_length_m=50 * np.pi, turn_angle_deg=360)
    assert np.isnan(geometry_route_features(loop)["sinuosity"])


def test_s_curve_and_turn_filters():
    road = generate_geometry("s_curve")
    result = geometry_route_features(road)
    assert result["left_turn_count"] == result["right_turn_count"] == 1
    assert result["net_heading_change_deg"] == pytest.approx(0, abs=1e-9)
    for limits in (
        {"min_turn_length_m": 100},
        {"min_turn_angle_deg": 90},
        {"min_curvature_per_m": 0.02},
    ):
        assert geometry_route_features(road, **limits)["left_turn_count"] == 0


def test_reversal():
    road = generate_geometry("sharp_curve", turn_direction="right")
    reverse = RoadGeometry(400 - road.distance_m[::-1], road.x_m[::-1], road.y_m[::-1])
    a, b = map(geometry_route_features, (road, reverse))
    np.testing.assert_allclose(point_curvature(road), -point_curvature(reverse)[::-1], atol=1e-14)
    for key in ("avg_abs_curvature_per_m", "max_abs_curvature_per_m", "sharp_curve_distance_m"):
        assert a[key] == pytest.approx(b[key])
    assert a["right_turn_count"] == b["left_turn_count"] == 1
    assert a["max_continuous_right_turn_m"] == pytest.approx(b["max_continuous_left_turn_m"])


def test_direction_and_segment_boundaries():
    profile = RoadProfile([0, 20, 65, 100], [0, 0, 4.5, 1])
    road = generate_geometry(
        "sharp_curve",
        road_length_m=100,
        turn_radius_m=40,
        turn_angle_deg=np.rad2deg(100 / 40),
        sampling_interval_m=3,
    )
    stats = route_features(profile)
    assert stats["max_continuous_steep_distance_m"] == 80
    assert stats["max_continuous_steep_uphill_m"] == stats["steep_uphill_distance_m"] == 45
    assert stats["max_continuous_steep_downhill_m"] == stats["steep_downhill_distance_m"] == 35
    assert segment_features(profile)[1]["steep_uphill_distance_m"] == 15
    result = geometry_route_features(road, profile)
    assert result["max_continuous_steep_curve_m"] == 80
    assert result["steep_uphill_curve_distance_m"] == 45
    assert result["steep_downhill_curve_distance_m"] == 35
    segments = geometry_segment_features(road, profile, segment_length_m=37)
    assert [s["steep_curve_distance_m"] for s in segments] == [17, 37, 26]
    assert sum(s["net_heading_change_deg"] for s in segments) == pytest.approx(np.rad2deg(2.5))


def test_same_segment_disjoint_regions():
    road = generate_geometry("sharp_curve", road_length_m=200, sampling_interval_m=1)
    for start, expected in [(20, 0), (85, 30), (110, 15 * np.pi / 2 - 10)]:
        profile = RoadProfile([0, start, start + 30, 200], [0, 0, 4.5, 4.5])
        stats = geometry_segment_features(road, profile, 200)[0]
        assert stats["steep_curve_distance_m"] == pytest.approx(expected)
        assert stats["max_grade_on_sharp_curve_pct"] == pytest.approx(15 if expected else 0)
        assert stats["max_curvature_on_steep_grade_per_m"] == pytest.approx(
            1 / 30 if expected else 0
        )


@pytest.mark.parametrize("step", [1, 2, 5, 10])
def test_resolution(step):
    road = generate_geometry("sharp_curve", road_length_m=200, sampling_interval_m=step)
    stats = geometry_route_features(road)
    # Transition estimates mix adjacent chords; allow 0.03 degrees at 10 m spacing.
    assert stats["total_turning_angle_deg"] == pytest.approx(90, abs=0.03)
    assert stats["sharp_curve_distance_m"] == pytest.approx(15 * np.pi)
    assert stats["min_turn_radius_m"] == pytest.approx(30)
