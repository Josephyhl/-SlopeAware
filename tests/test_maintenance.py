from datetime import UTC, datetime

import numpy as np
import pytest

from slopeaware.roads.attributes import RoadAttributes, RoadInterval, SurfaceProfile
from slopeaware.roads.features import surface_route_features
from slopeaware.roads.maintenance import MaintenanceObservation, MaintenancePolicy
from slopeaware.simulation.geometry import generate_geometry
from slopeaware.terrain.profile import RoadProfile


@pytest.mark.parametrize(
    "field", ["hours_since_plowing", "hours_since_salting", "hours_since_sanding"]
)
@pytest.mark.parametrize("bad", [-1, np.inf, np.nan])
def test_elapsed_times(field, bad):
    with pytest.raises(ValueError):
        MaintenanceObservation(**{field: bad})


def test_observation_metadata():
    with pytest.raises(ValueError):
        MaintenanceObservation(observation_time=datetime(2025, 1, 1))
    with pytest.raises(ValueError):
        MaintenanceObservation(is_plowed=0)
    with pytest.raises(ValueError):
        MaintenanceObservation(observation_source="speculation")
    time = datetime(2025, 1, 1, tzinfo=UTC)
    record = MaintenanceObservation(
        observation_time=time, is_sanded=False, observation_source="official"
    )
    assert record.is_plowed is None and record.is_sanded is False
    assert record.observation_time == time


def test_history_and_weighting():
    old = MaintenanceObservation(is_plowed=True, hours_since_plowing=4)
    parts = (
        RoadInterval(
            0,
            10,
            attributes=RoadAttributes(road_width_m=3, is_private=True),
            policy=MaintenancePolicy(True, "shared", "regular"),
            observation=MaintenanceObservation(False, False, hours_since_plowing=30),
        ),
        RoadInterval(
            10,
            40,
            attributes=RoadAttributes(road_width_m=7, is_private=False),
            observation=MaintenanceObservation(True, True, hours_since_plowing=2),
        ),
        RoadInterval(40, 100, history=(old,)),
    )
    stats = surface_route_features(
        SurfaceProfile(100, parts),
        RoadProfile([0, 100], [0, 0]),
        generate_geometry("straight", road_length_m=100),
    )
    assert stats["avg_road_width_m"] == 6
    assert stats["min_road_width_m"] == 3
    assert stats["road_width_coverage_ratio"] == 0.4
    assert stats["avg_hours_since_plowing"] == 9
    assert stats["max_hours_since_plowing"] == 30
    assert stats["hours_since_plowing_coverage_distance_m"] == 40
    assert stats["maintenance_observation_coverage_ratio"] == 0.4
    assert stats["unknown_plowing_distance_m"] == 60
    assert stats["winter_maintained_distance_m"] == 10
    assert stats["unknown_winter_maintenance_distance_m"] == 90
    assert stats["unknown_sanding_distance_m"] == 100
    assert stats["maintenance_transition_count"] == 2
