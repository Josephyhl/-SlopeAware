import hashlib
import json
from pathlib import Path

import numpy as np

from slopeaware.friction.mixed_surface import validate_policy
from slopeaware.friction.tires import DEVICES, TIRES
from slopeaware.roads.surface import SurfaceMaterial
from slopeaware.simulation.geometry import GEOMETRY_TYPES
from slopeaware.simulation.roads import ROAD_TYPES
from slopeaware.simulation.weather import SCENARIOS
from slopeaware.vehicle.parameters import SYNTHETIC_PRESETS, SYNTHETIC_UTILIZATION

FEATURE_VERSION = "7A.1"
TARGET_VERSION = "6C.1"
FAMILIES = {
    "elevation": ROAD_TYPES,
    "geometry": GEOMETRY_TYPES,
    "weather": tuple(SCENARIOS),
    "material": (*[s.value for s in SurfaceMaterial], "asphalt_gravel", "asphalt_dirt"),
    "maintenance": ("before", "during", "after", "multiple", "none", "unknown"),
    "vehicle": tuple(SYNTHETIC_PRESETS),
    "drive": tuple(SYNTHETIC_UTILIZATION),
    "tire": TIRES[:-1],
    "device": DEVICES[:-1],
    "transmission": ("manual", "automatic"),
    "speed": tuple(str(k) for k in range(5, 41, 5)),
    "design": ("diverse", "challenge", "stress", "spatial"),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def target_version(cfg):
    return "6C.mixture.1" if "contact" in cfg else TARGET_VERSION


def fingerprint(cfg):
    execution = {"workers", "batch_size", "checkpoint_frequency", "output_dir", "mc_batch_size"}
    return digest(
        [
            cfg.get("feature_version", FEATURE_VERSION),
            target_version(cfg),
            {k: v for k, v in cfg.items() if k not in execution},
        ]
    )


def validate_config(c):
    for key in (
        "roads",
        "per_road",
        "samples",
        "workers",
        "batch_size",
        "mc_batch_size",
        "checkpoint_frequency",
        "history_hours",
        "minimum_evaluable",
    ):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(key)
    if (
        c["roads"] * c["per_road"] != c["configurations"]
        or c["samples"] < c["minimum_evaluable"]
        or not 0 <= c["minimum_coverage"] <= 1
        or c["history_hours"] < 24
        or type(c["seed"]) is not int
        or c["seed"] < 0
    ):
        raise ValueError("Invalid dataset size, seed, history or quality settings")
    if (
        len(c["fractions"]) != 3
        or min(c["fractions"]) < 0
        or not np.isclose(sum(c["fractions"]), 1)
    ):
        raise ValueError("Invalid split fractions")
    for name, choices in FAMILIES.items():
        w = c["weights"][name]
        if (
            not set(w) <= set(choices)
            or not w
            or not all(np.isfinite(x) and x > 0 for x in w.values())
        ):
            raise ValueError(name)
    for key in ("length_m", "radius_m", "grade_magnitude_pct", "stop_count"):
        a, b = c[key]
        if not 0 <= a <= b or not np.isfinite(b) or (key != "stop_count" and a <= 0):
            raise ValueError(key)
    if not all(type(x) is int for x in c["stop_count"]) or c["length_m"][0] <= 2:
        raise ValueError("Invalid stop or length range")
    if (
        not np.isfinite(c["spacing_m"])
        or not 0 < c["spacing_m"]
        or c["resistance"]
        not in (
            "synthetic_depth",
            "effective",
            "disabled",
        )
    ):
        raise ValueError("Invalid spacing or resistance")
    if c["uncertainty"] not in ("none", "combined", "snow", "tire"):
        raise ValueError("Unknown uncertainty")
    for kind in c["weights"]["vehicle"]:
        if len(c["presets"][kind]) != 2 or not all(
            np.isfinite(v) and v > 0 for v in c["presets"][kind]
        ):
            raise ValueError("Invalid preset")
    if "contact" in c:
        validate_policy(**c["contact"])
    if c.get("feature_version", FEATURE_VERSION) not in (FEATURE_VERSION, "7C"):
        raise ValueError("Unknown feature version")
    uses = {*c["weights"]["design"], *c.get("training_design", ())}
    if ("spatial" in uses) != ("spatial" in c):
        raise ValueError("Spatial design requires spatial settings")
    if "spatial" in c:
        s = c["spatial"]
        lo, hi = s["coverage"]
        if (
            not 0 < lo <= hi < 1
            or type(s["max_patches"]) is not int
            or s["max_patches"] < 1
            or not set(s["weather"]) <= set(FAMILIES["weather"])
            or not set(s["material"]) <= set(FAMILIES["material"])
            or not set(s["anchor"]) <= {"climb", "descent", "curve", "stop", "anywhere"}
            or not set(s["mechanism"]) <= {"maintenance", "shade", "seep", "shelter"}
            or not all(v > 0 for k in ("material", "anchor", "mechanism") for v in s[k].values())
        ):
            raise ValueError("Invalid spatial surface settings")
    if "training_design" in c:
        if (
            Path(c["output_dir"]).resolve() == Path(c["reference"]).resolve()
            or c["name"] == "pilot_v1"
        ):
            raise ValueError("Cannot replace reference dataset")
        design = c["training_design"]
        if (
            not design
            or not set(design) <= set(FAMILIES["design"]) | {"boundary"}
            or not all(np.isfinite(v) and v > 0 for v in design.values())
        ):
            raise ValueError("Invalid training design")
        b = c["boundary"]
        if (
            not b["material"]
            or not set(b["material"]) <= set(FAMILIES["material"])
            or not all(np.isfinite(v) and v > 0 for v in b["material"].values())
        ):
            raise ValueError("Invalid boundary material distribution")
        for k in (
            "grade_magnitude_pct",
            "radius_m",
            "speed_kmh",
            "temperature_c",
            "snowfall_cm",
            "plow_age_h",
            "stop_count",
        ):
            lo, hi = b[k]
            if not np.isfinite([lo, hi]).all() or lo > hi or (k != "temperature_c" and lo <= 0):
                raise ValueError(k)
        if (
            not all(type(v) is int for v in b["stop_count"])
            or not any(
                b["speed_kmh"][0] <= int(k) <= b["speed_kmh"][1] for k in c["weights"]["speed"]
            )
            or b["plow_age_h"][1] > c["history_hours"]
            or b["grade_magnitude_pct"][1] > c["grade_magnitude_pct"][1]
        ):
            raise ValueError("Boundary controls outside simulation domain")
    return c


def load_config(path):
    return validate_config(json.loads(Path(path).read_text()))
