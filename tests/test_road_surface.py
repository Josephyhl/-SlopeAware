import numpy as np
import pytest

from slopeaware.roads.attributes import RoadAttributes, RoadInterval, SurfaceProfile
from slopeaware.roads.surface import SurfaceMaterial, surface_class
from slopeaware.simulation.surfaces import generate_surface


@pytest.mark.parametrize("material", list(SurfaceMaterial))
def test_classification(material):
    expected = "unpaved"
    if material.value in {"asphalt", "paving_stones", "concrete"}:
        expected = "paved"
    elif material.value == "unknown":
        expected = "unknown"
    section = RoadInterval(0, 1, material.value)
    assert section.surface_material is material
    assert surface_class(section.surface_material) == expected
    assert section.attributes.is_private is None
    assert section.policy.winter_maintenance is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"road_width_m": 0},
        {"road_width_m": np.nan},
        {"road_width_m": np.inf},
        {"lane_count": 1.5},
        {"lane_count": 0},
        {"lane_count": True},
        {"is_private": 0},
        {"road_type": "invalid"},
    ],
)
def test_invalid_attributes(kwargs):
    with pytest.raises(ValueError):
        RoadAttributes(**kwargs)


def test_gaps_and_unknown_flags():
    surface = SurfaceProfile(100, (RoadInterval(60, 95, "gravel"), RoadInterval(5, 40, "asphalt")))
    assert [s.start_distance_m for s in surface.intervals] == [0, 5, 40, 60, 95]
    for s in surface.intervals[::2]:
        assert surface_class(s.surface_material) == "unknown"
        assert s.observation.is_plowed is s.attributes.is_oneway is None
    assert surface.has_stop_sign is None
    assert SurfaceProfile(1, stop_locations_m=()).has_stop_sign is False
    assert surface_class(None) == "unknown"


@pytest.mark.parametrize(
    "bounds", [[(-1, 3)], [(0, 0)], [(0, 4), (3, 7)], [(0, 11)], [(0, np.inf)]]
)
def test_bad_intervals(bounds):
    with pytest.raises(ValueError):
        SurfaceProfile(10, tuple(RoadInterval(*pair) for pair in bounds))


def test_random_sections():
    name = "mixed_surface_mountain_road"
    first = generate_surface(name, 517, random_seed=26)
    assert first == generate_surface(name, 517, random_seed=26)
    assert first != generate_surface(name, 517, random_seed=27)
    assert all(s.end_distance_m - s.start_distance_m >= 50 for s in first.intervals)
    fixed = generate_surface(
        name, material_proportions={"fine_gravel": 1}, maintenance_probability=0
    )
    assert all(
        s.surface_material == "fine_gravel" and s.observation.is_plowed is False
        for s in fixed.intervals
    )
    missing = generate_surface(name, missing_rate=1)
    assert missing.intervals == (RoadInterval(0, 1000),)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_section_length_m": 0},
        {"plowing_probability": 1.1},
        {"material_proportions": {"sand": 0.4}},
        {"missing_rate": -1},
    ],
)
def test_random_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_surface("partially_unknown_road", **kwargs)
