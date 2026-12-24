from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal, get_args

from slopeaware.friction.tires import TireConfiguration

VehicleType = Literal["sedan", "hatchback", "crossover", "suv", "pickup", "van", "unknown"]
Drivetrain = Literal["fwd", "rwd", "awd", "four_wd", "unknown"]
Transmission = Literal["manual", "automatic", "unknown"]


def number(value, *, minimum=None):
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not isfinite(value)
        or (minimum is not None and value < minimum)
    ):
        raise ValueError("Invalid physical input")
    return float(value)


@dataclass(frozen=True)
class VehicleConfiguration:
    vehicle_type: VehicleType
    drivetrain: Drivetrain
    tire: TireConfiguration
    transmission: Transmission = "unknown"
    vehicle_mass_kg: float | None = None
    ground_clearance_mm: float | None = None
    manufacturer: str | None = None
    model: str | None = None

    def __post_init__(self):
        if self.vehicle_type not in get_args(VehicleType) or self.drivetrain not in get_args(
            Drivetrain
        ):
            raise ValueError("Unknown vehicle category or drivetrain")
        if self.transmission not in get_args(Transmission) or not isinstance(
            self.tire, TireConfiguration
        ):
            raise ValueError("Invalid transmission or tire configuration")
        for x in (self.vehicle_mass_kg, self.ground_clearance_mm):
            if x is not None and number(x) <= 0:
                raise ValueError("Mass and clearance must be positive")
        for name in (self.manufacturer, self.model):
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise ValueError("Invalid vehicle metadata")


@dataclass(frozen=True)
class Assumptions:
    traction_utilization: float | None
    crr: float | None
    snow_resistance_n: float | None = 0.0
    source: str = "synthetic control"
    rolling_basis: Literal["background", "effective", "unspecified"] = "unspecified"

    def __post_init__(self):
        if (
            self.traction_utilization is not None
            and number(self.traction_utilization, minimum=0) > 1
        ):
            raise ValueError("Utilization must be in [0, 1]")
        for x in (self.crr, self.snow_resistance_n):
            if x is not None:
                number(x, minimum=0)
        if self.rolling_basis not in ("effective", "background", "unspecified"):
            raise ValueError("Invalid rolling basis")
        if self.rolling_basis == "effective" and self.snow_resistance_n not in (None, 0):
            raise ValueError("Effective rolling already includes snow")
        if not self.source.strip():
            raise ValueError("Provide scenario provenance")
