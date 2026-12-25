"""Prediction-time route aggregates approved for the dataset."""

CATEGORIES = ("vehicle_type", "drivetrain", "tire_type", "traction_device", "transmission")
GROUPS = {
    "terrain": {
        "total_distance_m": "Total horizontal length",
        "avg_grade_pct": "100 times net elevation change divided by length",
        "max_uphill_grade_pct": "Maximum positive grade or zero",
        "max_downhill_grade_pct": "Largest descent magnitude or zero",
        "grade_std_pct": "Length-weighted standard deviation of grade",
        "elevation_gain_m": "Sum of positive elevation changes",
        "elevation_loss_m": "Magnitude of summed negative elevation changes",
        "steep_distance_m": "Length at absolute grade at least 8%",
        "max_continuous_steep_distance_m": "Longest connected steep length",
        "steep_uphill_distance_m": "Steep length ascending",
        "steep_downhill_distance_m": "Steep length descending",
    },
    "geometry": {
        "avg_abs_curvature_per_m": "Length-weighted mean absolute curvature",
        "max_abs_curvature_per_m": "Peak absolute interval curvature",
        "curvature_std_per_m": "Length-weighted standard deviation of signed curvature",
        "min_turn_radius_m": "Reciprocal peak absolute curvature, absent for a straight route",
        "is_straight": "One when peak curvature is zero",
        "sinuosity": "Length divided by endpoint separation",
        "sharp_curve_distance_m": "Length with turn radius at most 50 m",
        "sharp_turn_count": "Number of connected sharp turns",
        "left_turn_count": "Number of left turns",
        "right_turn_count": "Number of right turns",
        "total_abs_heading_change_deg": "Sum of absolute interval heading changes",
        "net_heading_change_deg": "Sum of signed interval heading changes",
    },
    "interaction": {
        **{
            k + "_distance_m": "Intersection length of " + k.replace("_", " ") + " intervals"
            for k in (
                "steep_curve",
                "steep_uphill_curve",
                "steep_downhill_curve",
                "steep_unpaved",
                "steep_unplowed",
                "steep_curve_unplowed",
            )
        },
        "uphill_stop_count": "Stops with positive 10 m forward grade",
        "downhill_stop_count": "Stops with negative 10 m forward grade",
        "steep_uphill_stop_count": "Stops with forward grade at least 8%",
        "max_uphill_grade_at_stop_pct": "Largest positive forward stop grade or zero if none rises",
    },
    "attributes": {
        **{
            k + "_ratio": "Fraction of route length classified as " + k.replace("_", " ")
            for k in (
                "asphalt",
                "concrete",
                "gravel",
                "dirt",
                "ground",
                "compacted",
                "fine_gravel",
                "sand",
                "paving_stones",
                "unknown_surface",
                "paved",
                "unpaved",
                "private",
                "winter_maintained",
                "plowed",
                "unknown_plowing",
                "salted",
                "sanded",
                "maintenance_observation_coverage",
            )
        },
        "avg_road_width_m": "Length-weighted mean known width",
        "stop_sign_count": "Total inventoried stops",
        "avg_hours_since_plowing": "Length-weighted mean reported plow age where available",
    },
    "weather": {
        "avg_temperature_c": "Time-weighted mean air temperature",
        "min_temperature_c": "Lowest observed temperature",
        "max_temperature_c": "Highest observed temperature",
        "current_temperature_c": "Air temperature at cutoff",
        "hours_below_freezing": "Time with interpolated temperature below zero",
        "total_snowfall_cm": "Integrated snowfall rate over history",
        "snowfall_last_6h_cm": "Integrated snowfall over trailing six hours",
        "total_rainfall_mm": "Integrated rainfall rate over history",
        "total_freezing_rain_mm": "Integrated freezing rain over history",
        "freeze_thaw_cycle_count": "Observed freeze and thaw cycles",
        "temperature_coverage_ratio": "Fraction of history with temperature coverage",
        "precipitation_coverage_ratio": "Fraction of history with precipitation coverage",
        "snowfall_since_plowing_cm": "Length-weighted snowfall since last known plow",
        "max_wind_speed_mps": "Highest observed interval wind speed",
        "cumulative_solar_energy_wh_m2": "Time integral of solar radiation",
    },
    "surface": {
        "estimated_snow_depth_cm": "Length-weighted estimated total physical snow depth",
        "estimated_ice_thickness_mm": "Length-weighted estimated ice thickness",
        "estimated_surface_temperature_c": "Length-weighted estimated surface temperature",
        "estimated_water_mm": "Length-weighted estimated liquid storage",
        **{
            "estimated_" + k + "_ratio": "Length fraction with estimated "
            + k.replace("_", " ")
            + " flag"
            for k in ("dry", "wet", "snow_covered", "icy", "slush", "unknown_surface_state")
        },
    },
    "vehicle": {
        **{k: "Reported " + k.replace("_", " ") for k in CATEGORIES},
        "speed_kmh": "Supplied experimental operating speed",
        "ground_clearance_mm": "Reported clearance if independently available",
        "vehicle_mass_kg": "Reported mass if independently available",
    },
}
SPATIAL_SURFACE = {
    **{
        f"{zone}_{key}_distance_m": f"Exact intersection length of {zone.replace('_', ' ')} "
        f"intervals with estimated {label}"
        for key, label in (("ice", "ice"), ("snow", "fresh or packed snow"))
        for zone in ("steep", "steep_uphill", "steep_downhill", "sharp", "steep_curve")
    },
    **{
        f"max_grade_on_{key}_pct": f"Largest absolute grade under estimated {key}"
        for key in ("ice", "snow")
    },
    **{
        f"max_curvature_on_{key}_per_m": f"Largest absolute curvature under estimated {key}"
        for key in ("ice", "snow")
    },
    "max_continuous_icy_distance_m": "Longest connected estimated icy length",
    "max_continuous_snow_distance_m": "Longest connected estimated snow-covered length",
    "icy_stop_count": "Stops on estimated ice",
    "steep_uphill_icy_stop_count": "Stops on estimated ice with forward grade at least 8%",
    "snow_covered_stop_count": "Stops on estimated snow",
    "steep_uphill_snow_stop_count": "Stops on estimated snow with forward grade at least 8%",
}
DERIVED = tuple(name for group, fields in GROUPS.items() if group != "vehicle" for name in fields)
UNITS = {
    "_per_m": "1/m",
    "_wh_m2": "Wh/m²",
    "_pct": "%",
    "_deg": "degree",
    "_m": "m",
    "_c": "°C",
    "_mm": "mm",
    "_cm": "cm",
    "_mps": "m/s",
    "_kg": "kg",
    "_kmh": "km/h",
    "_count": "count",
}


def feature_schema(spatial=False):
    result = {}
    groups = GROUPS | ({"spatial_surface": SPATIAL_SURFACE} if spatial else {})
    for group, fields in groups.items():
        for key, definition in fields.items():
            unit = next((u for suffix, u in UNITS.items() if key.endswith(suffix)), "1")
            if "hours" in key:
                unit = "h"
            result[key] = dict(
                name=key,
                dtype="category" if key in CATEGORIES else "float64",
                unit=unit,
                group=group,
                definition=definition,
                available_at_prediction=True,
                missing="NA if unavailable or undefined",
                role="deployment" if group == "vehicle" else "derived",
            )
    return result


INDICATORS = {
    "has_curve": ("geometry", "is_straight equals zero"),
    "has_stop": ("attributes", "stop_sign_count greater than zero"),
    "plowing_unknown": ("attributes", "unknown_plowing_ratio greater than zero"),
    "plow_age_available": ("attributes", "avg_hours_since_plowing observed"),
}
