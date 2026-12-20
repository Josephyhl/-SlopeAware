import numpy as np
import pytest

from slopeaware.simulation.geometry import GEOMETRY_TYPES, generate_geometry
from slopeaware.terrain.geometry import RoadGeometry
from slopeaware.terrain.profile import RoadProfile


@pytest.mark.parametrize("kind", GEOMETRY_TYPES)
def test_endpoint_and_chords(kind):
    road = generate_geometry(kind, road_length_m=403, sampling_interval_m=7)
    assert road.distance_m[-1] == 403
    ds = np.diff(road.distance_m)
    assert ds.max() <= 7 + 1e-12
    assert np.all(np.hypot(np.diff(road.x_m), np.diff(road.y_m)) <= ds + 1e-10)


def test_tangent_and_arc_endpoints():
    length = 50 * np.pi / 2
    road = generate_geometry(
        "sharp_curve",
        road_length_m=length + 40,
        turn_radius_m=50,
        sampling_interval_m=8,
        initial_heading_deg=90,
        turn_direction="right",
    )
    for d, x, y in [(20, 0, 20), (20 + length, 50, 70), (40 + length, 70, 70)]:
        i = np.argmin(abs(road.distance_m - d))
        np.testing.assert_allclose(
            [road.distance_m[i], road.x_m[i], road.y_m[i]], [d, x, y], atol=1e-12
        )
    assert np.hypot(np.diff(road.x_m), np.diff(road.y_m)).sum() < road.distance_m[-1]


@pytest.mark.parametrize("kind", ["winding_road", "mixed_mountain_road"])
def test_seed(kind):
    road = generate_geometry(kind)
    np.testing.assert_array_equal(road.y_m, generate_geometry(kind, random_seed=42).y_m)
    assert not np.allclose(road.y_m, generate_geometry(kind, random_seed=43).y_m)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"road_length_m": 10},
        {"turn_radius_m": 0},
        {"turn_angle_deg": 361},
        {"turn_direction": "up"},
        {"sampling_interval_m": 0},
        {"initial_heading_deg": np.inf},
        {"extra_samples_m": (-1,)},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_geometry("sharp_curve", **kwargs)


@pytest.mark.parametrize(
    "d,x,y",
    [
        ([0], [0], [0]),
        ([0, 1], [0, 1], [0]),
        ([0, 1], [0, 0], [0, 0]),
        ([1, 2], [0, 1], [0, 0]),
        ([0, 0], [0, 1], [0, 0]),
        ([0, 1], [0, 2], [0, 0]),
        ([0, np.inf], [0, 1], [0, 0]),
        ([0, 1], [0, np.nan], [0, 0]),
    ],
)
def test_invalid_coordinates(d, x, y):
    with pytest.raises(ValueError):
        RoadGeometry(d, x, y)


def test_union_grid():
    road = RoadGeometry([0, 3, 10], [0, 3, 10], [0, 0, 0])
    result = road.coordinates_3d(RoadProfile([0, 4, 10], [1, 5, 5]))
    np.testing.assert_allclose(result, [[0, 0, 0, 1], [3, 3, 0, 4], [4, 4, 0, 5], [10, 10, 0, 5]])
    with pytest.raises(ValueError):
        road.coordinates_3d(RoadProfile([0, 9], [0, 0]))
