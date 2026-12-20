"""Synthetic scenarios and section probabilities are illustrative research inputs."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from slopeaware.roads.attributes import RoadAttributes, RoadInterval, SurfaceProfile
from slopeaware.roads.maintenance import MaintenanceObservation, MaintenancePolicy
from slopeaware.roads.surface import SurfaceMaterial
from slopeaware.simulation.geometry import generate_geometry
from slopeaware.simulation.roads import generate_road
from slopeaware.terrain.geometry import RoadGeometry

PRESETS = {
    "maintained_asphalt": ("asphalt", True, True),
    "maintained_concrete": ("concrete", True, True),
    "maintained_gravel": ("gravel", True, False),
    "unmaintained_gravel": ("gravel", False, False),
    "unmaintained_dirt": ("dirt", False, False),
    "private_driveway": ("compacted", True, False),
}
SCENARIOS = (*PRESETS, "mixed_surface_mountain_road", "partially_unknown_road")


def _section(a, b, material, maintained, plowed, salted, sanded=None, private=False):
    return RoadInterval(
        a,
        b,
        SurfaceMaterial(material),
        RoadAttributes(
            "driveway" if private else "residential",
            3 if private else 6,
            1 if private else 2,
            private,
            False,
            False,
        ),
        MaintenancePolicy(
            maintained, "private" if private else "municipal", "regular" if maintained else "none"
        ),
        MaintenanceObservation(
            plowed, salted, sanded, 3 if plowed else None, observation_source="synthetic"
        ),
    )


def generate_surface(
    scenario: str,
    road_length_m: float = 1000,
    *,
    random_seed: int = 42,
    material_proportions: Mapping[str, float] | None = None,
    maintenance_probability: float = 0.8,
    plowing_probability: float = 0.85,
    salting_probability: float = 0.6,
    sanding_probability: float = 0.3,
    missing_rate: float | None = None,
    min_section_length_m: float = 50,
    stop_locations_m: tuple[float, ...] = (),
) -> SurfaceProfile:
    """Random presets use section material weights and action probabilities given maintenance.

    Missingness hides entire sections. Defaults are 30% for partially unknown, zero otherwise.
    """
    if scenario not in SCENARIOS or not np.isfinite(road_length_m) or road_length_m <= 0:
        raise ValueError("Invalid scenario or length")
    if scenario in PRESETS:
        material, maintained, salted = PRESETS[scenario]
        section = _section(
            0,
            road_length_m,
            material,
            maintained,
            maintained,
            salted,
            private=scenario == "private_driveway",
        )
        return SurfaceProfile(road_length_m, (section,), stop_locations_m)
    if missing_rate is None:
        missing_rate = 0.3 if scenario == "partially_unknown_road" else 0
    if not 0 < min_section_length_m <= road_length_m or not all(
        0 <= p <= 1
        for p in (
            maintenance_probability,
            plowing_probability,
            salting_probability,
            sanding_probability,
            missing_rate,
        )
    ):
        raise ValueError("Invalid section length or probability")
    if material_proportions is None:
        material_proportions = {"asphalt": 0.45, "gravel": 0.35, "dirt": 0.2}
    materials = [SurfaceMaterial(m) for m in material_proportions]
    weights = np.array(list(material_proportions.values()), dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Material proportions must be nonnegative and sum to one")
    rng = np.random.default_rng(random_seed)
    count = int(road_length_m / min_section_length_m)
    edges = np.linspace(0, road_length_m, count + 1)
    sections = []
    for a, b in zip(edges[:-1], edges[1:]):
        if rng.random() < missing_rate:
            continue
        material = materials[rng.choice(len(materials), p=weights / weights.sum())]
        maintained = bool(rng.random() < maintenance_probability)
        actions = [
            maintained and bool(rng.random() < p)
            for p in (plowing_probability, salting_probability, sanding_probability)
        ]
        sections.append(_section(a, b, material, maintained, *actions))
    return SurfaceProfile(road_length_m, tuple(sections), stop_locations_m)


def controlled_roads():
    """Shared 500 m road with a 90-degree bend centered on the climb."""
    profile = generate_road("custom", road_length_m=500, segments=[(300, 0), (100, 12), (100, 0)])
    bend = generate_geometry("sharp_curve", road_length_m=300, sampling_interval_m=1)
    geometry = RoadGeometry(
        np.r_[0, bend.distance_m + 200], np.r_[0, bend.x_m + 200], np.r_[0, bend.y_m]
    )

    def section(a, b, material, plowed):
        return _section(a, b, material, True, plowed, material == "asphalt")

    def road(*sections):
        return SurfaceProfile(500, sections, ())

    first = section(0, 300, "asphalt", True)
    last = section(400, 500, "asphalt", True)
    d = road(first, section(300, 400, "gravel", False), last)
    cases = {
        "A": road(section(0, 500, "asphalt", True)),
        "B": road(section(0, 500, "gravel", True)),
        "C": road(section(0, 500, "gravel", False)),
        "D": d,
        "E": road(section(0, 100, "gravel", False), section(100, 500, "asphalt", True)),
        "F": road(first, section(300, 400, "gravel", None), last),
        "G": replace(d, stop_locations_m=(320,)),
        "H": replace(d, stop_locations_m=(200,)),
    }
    return profile, geometry, cases
