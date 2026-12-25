from dataclasses import replace

import numpy as np

from slopeaware.risk.diagnostics import DEFAULT_FEATURES, deployment_features
from slopeaware.roads.features import surface_route_features
from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.surface.features import surface_state_features
from slopeaware.weather.features import maintenance_features, weather_features

from .schema import CATEGORIES, SPATIAL_SURFACE, feature_schema

SCHEMA = feature_schema()
FULL_SCHEMA = feature_schema(spatial=True)
SPATIAL = tuple(SPATIAL_SURFACE)


def schema(cfg):
    return FULL_SCHEMA if cfg.get("feature_version") == "7C" else SCHEMA


def model_inputs(frame):
    x = frame.drop(columns=["scenario_id", *SPATIAL], errors="ignore")
    if not x.columns.is_unique or set(x) != set(SCHEMA) or not set(x) <= DEFAULT_FEATURES:
        raise ValueError("Unregistered, duplicate or missing feature")
    return x


def extract(row, road, surface, weather, end, states):
    geometry, profile, _ = road
    sections = []
    accum = []
    lengths = []
    for section in surface.intervals:
        o = section.observation
        if o.observation_time is not None and o.observation_time > end:
            o = MaintenanceObservation()
        sections.append(replace(section, observation=o))
        if o.hours_since_plowing is not None:
            accum.append(maintenance_features(weather, end, o)["snowfall_since_plowing_cm"])
            lengths.append(section.end_distance_m - section.start_distance_m)
    if any(s.timestamp != end for s in states.values()):
        raise ValueError("Surface cutoff mismatch")
    surface = replace(surface, intervals=tuple(sections))
    features = surface_route_features(surface, profile, geometry) | weather_features(weather, end)
    features["snowfall_since_plowing_cm"] = np.average(accum, weights=lengths) if accum else np.nan
    features["is_straight"] = int(features["max_abs_curvature_per_m"] == 0)
    if features["is_straight"]:
        features["min_turn_radius_m"] = np.nan
    _, est = surface_state_features(
        surface, profile, geometry, states, segment_length_m=surface.road_length_m
    )
    for key, name in (
        ("snow_depth_cm", "snow_depth_cm"),
        ("ice_thickness_mm", "ice_thickness_mm"),
        ("surface_temperature_c", "surface_temperature_c"),
        ("water_mm", "surface_water_mm"),
    ):
        features["estimated_" + key] = est["avg_" + name]
    features.update({k: est[k] for k in SPATIAL})
    for key in ("dry", "wet", "snow_covered", "icy", "slush", "unknown_surface_state"):
        features["estimated_" + key + "_ratio"] = est[key + "_distance_m"] / surface.road_length_m
    features.update({key: row[key] for key in (*CATEGORIES, "speed_kmh")})
    # Preset specifications are simulator inputs unless independently reported.
    for key in ("vehicle_mass_kg", "ground_clearance_mm"):
        features[key] = row.get("reported_" + key, np.nan)
    return deployment_features({k: features[k] for k in FULL_SCHEMA})


UNAVAILABLE = ("ground_clearance_mm", "vehicle_mass_kg")


def pilot_inputs(frame):
    """Project the unchanged 88-column export to the Phase 7A.1 default matrix."""
    x = model_inputs(frame)
    return x.drop(columns=[*UNAVAILABLE, "is_straight"]).assign(
        has_curve=1 - x.is_straight,
        has_stop=x.stop_sign_count.astype("Float64").gt(0).astype("Int8"),
        plowing_unknown=x.unknown_plowing_ratio.astype("Float64").gt(0).astype("Int8"),
        plow_age_available=x.avg_hours_since_plowing.notna().astype("Int8"),
    )
