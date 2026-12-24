"""Hypothetical dimensionless peak coefficients for software experiments."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

from slopeaware.roads.surface import SurfaceMaterial

from .tires import Device, TireConfiguration, TireType

Direction = Literal["traction", "braking", "lateral"]
DIRECTIONS = get_args(Direction)
CONDITIONS = ("dry", "wet", "fresh_snow", "packed_snow", "ice", "slush", "mixed", "unknown")


@dataclass(frozen=True)
class Band:
    central: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None

    def __post_init__(self):
        c, lo, hi = self.central, self.lower_bound, self.upper_bound
        if any(
            v is not None and (isinstance(v, bool) or not isfinite(v) or v < 0) for v in (c, lo, hi)
        ):
            raise ValueError("Expected finite nonnegative coefficients")
        if lo is None or hi is None:
            if not (lo is hi is c is None):
                raise ValueError("Both scenario bounds are required")
        elif lo > hi or (c is not None and not lo <= c <= hi):
            raise ValueError("Inconsistent coefficient bounds")


@dataclass(frozen=True)
class Parameter:
    tire_type: TireType
    condition: str
    material: SurfaceMaterial
    device: Device
    direction: Direction
    band: Band
    parameter_source: str
    source_reference: str
    notes: str
    calibration_status: Literal["synthetic", "calibrated"] = "synthetic"
    temperature_range_c: tuple[float, float] | None = None
    speed_range_mps: tuple[float, float] | None = None
    temperature_curve: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        TireConfiguration(self.tire_type, self.device)
        object.__setattr__(self, "material", SurfaceMaterial(self.material))
        if self.condition not in CONDITIONS or self.direction not in DIRECTIONS:
            raise ValueError("Invalid condition or direction")
        if self.calibration_status not in ("synthetic", "calibrated") or not all(
            s.strip() for s in (self.parameter_source, self.source_reference, self.notes)
        ):
            raise ValueError("Missing provenance or applicability")
        if self.calibration_status == "calibrated" and (
            self.parameter_source == "synthetic" or self.source_reference.startswith("fixture:")
        ):
            raise ValueError("Synthetic parameters cannot be calibrated by relabeling")
        for domain in (self.temperature_range_c, self.speed_range_mps):
            if domain is not None and (
                len(domain) != 2 or not all(map(isfinite, domain)) or domain[0] > domain[1]
            ):
                raise ValueError("Invalid parameter domain")
        if self.speed_range_mps and self.speed_range_mps[0] < 0:
            raise ValueError("Negative speed")
        if not isinstance(self.band, Band) or self.band.central is None:
            raise ValueError("A registry row requires a central estimate")
        if self.temperature_curve:
            last = -float("inf")
            for t, factor in self.temperature_curve:
                if not isfinite(t) or t <= last or not isfinite(factor) or factor < 0:
                    raise ValueError("Invalid temperature knots")
                last = t
            if len(self.temperature_curve) < 2 or self.temperature_range_c != (
                self.temperature_curve[0][0],
                last,
            ):
                raise ValueError("Curve must span its stated domain")


# Each triple lists traction, braking, lateral. Rows are independent test inputs.
ASPHALT = {
    "dry": {
        "summer": (0.85, 0.88, 0.79),
        "all_season": (0.80, 0.83, 0.75),
        "all_weather": (0.78, 0.81, 0.76),
        "winter": (0.73, 0.76, 0.69),
        "studded_winter": (0.68, 0.71, 0.64),
    },
    "wet": {
        "summer": (0.60, 0.64, 0.55),
        "all_season": (0.58, 0.61, 0.53),
        "all_weather": (0.61, 0.60, 0.55),
        "winter": (0.54, 0.58, 0.51),
        "studded_winter": (0.48, 0.50, 0.45),
    },
    "fresh_snow": {
        "summer": (0.19, 0.20, 0.16),
        "all_season": (0.30, 0.32, 0.26),
        "all_weather": (0.36, 0.37, 0.31),
        "winter": (0.40, 0.42, 0.35),
        "studded_winter": (0.38, 0.41, 0.34),
    },
    "packed_snow": {
        "summer": (0.15, 0.17, 0.13),
        "all_season": (0.24, 0.26, 0.21),
        "all_weather": (0.30, 0.31, 0.25),
        "winter": (0.36, 0.35, 0.30),
        "studded_winter": (0.37, 0.39, 0.32),
    },
    "ice": {
        "summer": (0.08, 0.09, 0.06),
        "all_season": (0.12, 0.13, 0.10),
        "all_weather": (0.14, 0.15, 0.11),
        "winter": (0.18, 0.19, 0.15),
        "studded_winter": (0.23, 0.24, 0.19),
    },
    "slush": {
        "summer": (0.22, 0.24, 0.18),
        "all_season": (0.32, 0.34, 0.27),
        "all_weather": (0.36, 0.38, 0.30),
        "winter": (0.35, 0.37, 0.32),
        "studded_winter": (0.33, 0.36, 0.28),
    },
}
OTHER = {
    ("gravel", "dry"): {"all_season": (0.55, 0.51, 0.45)},
    ("gravel", "wet"): {"all_season": (0.46, 0.43, 0.39)},
    ("gravel", "ice"): {"all_season": (0.13, 0.12, 0.09)},
    ("gravel", "fresh_snow"): {
        "all_season": (0.28, 0.29, 0.24),
        "all_weather": (0.34, 0.36, 0.30),
        "winter": (0.39, 0.40, 0.34),
        "studded_winter": (0.38, 0.40, 0.33),
    },
    ("dirt", "fresh_snow"): {
        "all_season": (0.27, 0.28, 0.23),
        "all_weather": (0.33, 0.34, 0.28),
        "winter": (0.37, 0.39, 0.32),
        "studded_winter": (0.36, 0.38, 0.31),
    },
}
DEVICES_ON_ASPHALT = {
    "snow_chains": {
        "fresh_snow": (0.48, 0.41, 0.29),
        "packed_snow": (0.44, 0.37, 0.28),
        "ice": (0.26, 0.22, 0.14),
        "slush": (0.31, 0.30, 0.23),
    },
    "snow_socks": {
        "fresh_snow": (0.41, 0.38, 0.30),
        "packed_snow": (0.35, 0.34, 0.26),
        "ice": (0.15, 0.14, 0.10),
        "slush": (0.30, 0.32, 0.24),
    },
}
ICE_CURVE = ((-20, 0.9), (-5, 1.0), (0, 0.75))


def _rows(material, condition, tire, device, values):
    for direction, value in zip(DIRECTIONS, values, strict=True):
        ice = (
            condition == "ice"
            and tire == "all_season"
            and material == "asphalt"
            and device == "none"
        )
        yield Parameter(
            tire,
            condition,
            material,
            device,
            direction,
            Band(value, value * 0.7, value * 1.3),
            "synthetic",
            "fixture:phase6a-v1",
            "Single-direction scenario only. Uncalibrated generic tire.",
            temperature_curve=ICE_CURVE if ice else (),
            temperature_range_c=(-20, 0) if ice else None,
        )


def synthetic_parameters():
    for condition, tires in ASPHALT.items():
        for tire, values in tires.items():
            yield from _rows("asphalt", condition, tire, "none", values)
    for (material, condition), tires in OTHER.items():
        for tire, values in tires.items():
            yield from _rows(material, condition, tire, "none", values)
    for device, conditions in DEVICES_ON_ASPHALT.items():
        for condition, values in conditions.items():
            yield from _rows("asphalt", condition, "all_season", device, values)


REGISTRY = tuple(synthetic_parameters())
