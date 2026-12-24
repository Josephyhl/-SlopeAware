"""Uncalibrated fixtures. Entries are independent scenario inputs."""

from slopeaware.friction.tires import TireConfiguration

from .configuration import Assumptions, VehicleConfiguration

# kg, mm
SYNTHETIC_PRESETS = {
    "sedan": (1500, 140),
    "hatchback": (1300, 135),
    "crossover": (1750, 180),
    "suv": (2100, 220),
    "pickup": (2300, 230),
    "van": (2000, 170),
}
SYNTHETIC_UTILIZATION = {"fwd": 0.6, "rwd": 0.6, "awd": 0.8, "four_wd": 0.8}
# Effective rolling coefficients, including snow effects where present.
SYNTHETIC_CRR = {
    "asphalt": {
        "dry": 0.012,
        "wet": 0.014,
        "fresh_snow": 0.02,
        "packed_snow": 0.018,
        "slush": 0.025,
        "ice": 0.015,
    },
    "concrete": {
        "dry": 0.012,
        "wet": 0.014,
        "fresh_snow": 0.02,
        "packed_snow": 0.018,
        "slush": 0.025,
    },
    "gravel": {"dry": 0.025, "wet": 0.03, "fresh_snow": 0.03, "packed_snow": 0.025, "slush": 0.035},
    "dirt": {"dry": 0.03, "wet": 0.035, "fresh_snow": 0.04, "packed_snow": 0.03, "slush": 0.045},
}


def synthetic_vehicle(
    kind, drivetrain, tire_type, transmission="automatic", *, presets=SYNTHETIC_PRESETS
):
    mass, clearance = presets[kind]
    return VehicleConfiguration(
        kind, drivetrain, TireConfiguration(tire_type), transmission, mass, clearance
    )


def synthetic_assumptions(
    vehicle, material, condition, *, utilization=SYNTHETIC_UTILIZATION, rolling=SYNTHETIC_CRR
):
    return Assumptions(
        utilization.get(vehicle.drivetrain),
        rolling.get(material, {}).get(condition),
        rolling_basis="effective",
        source="synthetic effective rolling / zero additional snow",
    )
