"""Closed deployment allowlist. Unregistered names never become default features."""

from slopeaware.dataset.schema import DERIVED, INDICATORS, SPATIAL_SURFACE

FEATURE_ROLES = {
    "deployment": (
        "vehicle_type",
        "drivetrain",
        "tire_type",
        "traction_device",
        "transmission",
        "vehicle_mass_kg",
        "ground_clearance_mm",
        "speed_kmh",
        "surface_material",
        "elevation_m",
        "distance_m",
        "is_plowed",
        "hours_since_plowing",
        "air_temperature_c",
        "precipitation_rate_mm_h",
        "stop_locations_m",
    ),
    "derived": (
        "grade_pct",
        "max_grade_pct",
        "curvature_per_m",
        *DERIVED,
        *SPATIAL_SURFACE,
        *INDICATORS,
        "historical_snowfall_mm",
    ),
    "latent": (
        "mu_traction",
        "mu_braking",
        "mu_lateral",
        "k_fresh",
        "k_packed",
        "k_underbody",
        "traction_utilization",
        "crr",
        "sampled_depth",
        "trial_id",
        "fresh_snow_depth_cm",
        "packed_snow_depth_cm",
        "snow_resistance_n",
        "random_seed",
        "parameter_source",
    ),
    "diagnostic": (
        "normalized_traction_margin",
        "combined_utilization",
        "traction_constraint",
        "route_exceedance_rate",
        "route_exceeded_sample_count",
        "route_wilson_low",
        "route_wilson_high",
        "expected_exceeded_distance_m",
        "interval_exceedance_rate",
        "stop_exceedance_rate",
        "runtime_s",
        "outcome",
    ),
}
DEFAULT_FEATURES = frozenset(FEATURE_ROLES["deployment"] + FEATURE_ROLES["derived"])


def deployment_features(record, columns=None):
    selected = DEFAULT_FEATURES if columns is None else frozenset(columns)
    if not selected <= DEFAULT_FEATURES:
        raise ValueError("Only registered deployment or pre-simulation features are permitted")
    return {k: v for k, v in record.items() if k in selected}
