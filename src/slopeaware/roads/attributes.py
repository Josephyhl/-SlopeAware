from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

from .maintenance import MaintenanceObservation, MaintenancePolicy, validate_flags
from .surface import SurfaceMaterial

RoadType = Literal[
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "service",
    "driveway",
    "track",
    "unclassified",
    "unknown",
]


@dataclass(frozen=True)
class RoadAttributes:
    road_type: RoadType = "unknown"
    road_width_m: float | None = None
    lane_count: int | None = None
    is_private: bool | None = None
    is_oneway: bool | None = None
    has_winter_closure: bool | None = None

    def __post_init__(self):
        if self.road_type not in get_args(RoadType):
            raise ValueError("Invalid road type")
        validate_flags(self.is_private, self.is_oneway, self.has_winter_closure)
        width = self.road_width_m
        if width is not None and (isinstance(width, bool) or not isfinite(width) or width <= 0):
            raise ValueError("Width must be positive and finite")
        if self.lane_count is not None and (
            type(self.lane_count) is not int or self.lane_count <= 0
        ):
            raise ValueError("Lane count must be a positive integer")


@dataclass(frozen=True)
class RoadInterval:
    start_distance_m: float
    end_distance_m: float
    surface_material: SurfaceMaterial = SurfaceMaterial.UNKNOWN
    attributes: RoadAttributes = RoadAttributes()
    policy: MaintenancePolicy = MaintenancePolicy()
    observation: MaintenanceObservation = MaintenanceObservation()
    history: tuple[MaintenanceObservation, ...] = ()

    def __post_init__(self):
        a, b = self.start_distance_m, self.end_distance_m
        if not (0 <= a < b and isfinite(b)):
            raise ValueError("Invalid road interval")
        material = (
            SurfaceMaterial.UNKNOWN
            if self.surface_material is None
            else SurfaceMaterial(self.surface_material)
        )
        object.__setattr__(self, "surface_material", material)
        object.__setattr__(self, "history", tuple(self.history))
        if not isinstance(self.attributes, RoadAttributes) or not isinstance(
            self.policy, MaintenancePolicy
        ):
            raise ValueError("Invalid road attributes or policy")
        if not all(
            isinstance(x, MaintenanceObservation) for x in (self.observation, *self.history)
        ):
            raise ValueError("Invalid maintenance observation")


@dataclass(frozen=True)
class SurfaceProfile:
    """Half-open intervals, final endpoint included. None means no stop inventory."""

    road_length_m: float
    intervals: tuple[RoadInterval, ...] = ()
    stop_locations_m: tuple[float, ...] | None = None

    def __post_init__(self):
        if not isfinite(self.road_length_m) or self.road_length_m <= 0:
            raise ValueError("Invalid road length")
        covered = []
        cursor = 0
        for section in sorted(self.intervals, key=lambda item: item.start_distance_m):
            if section.start_distance_m < cursor or section.end_distance_m > self.road_length_m:
                raise ValueError("Overlapping or out-of-bounds interval")
            if section.start_distance_m > cursor:
                covered.append(RoadInterval(cursor, section.start_distance_m))
            covered.append(section)
            cursor = section.end_distance_m
        if cursor < self.road_length_m:
            covered.append(RoadInterval(cursor, self.road_length_m))
        object.__setattr__(self, "intervals", tuple(covered))
        if self.stop_locations_m is not None:
            stops = tuple(sorted(self.stop_locations_m))
            if len(set(stops)) != len(stops) or any(
                not 0 <= s <= self.road_length_m for s in stops
            ):
                raise ValueError("Stops must be unique and within the road")
            object.__setattr__(self, "stop_locations_m", stops)

    @property
    def has_stop_sign(self) -> bool | None:
        return None if self.stop_locations_m is None else bool(self.stop_locations_m)
