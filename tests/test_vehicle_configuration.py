from dataclasses import replace
from math import inf, isnan, nan

import pytest

from slopeaware.friction.tires import TireConfiguration
from slopeaware.simulation.vehicle import BASE, fixed_friction
from slopeaware.vehicle.configuration import Assumptions, VehicleConfiguration
from slopeaware.vehicle.dynamics import dynamics
from slopeaware.vehicle.parameters import synthetic_assumptions, synthetic_vehicle
from slopeaware.vehicle.resistance import clearance


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(vehicle_type="bus"),
        dict(drivetrain="4x4"),
        dict(transmission="cvt"),
        dict(tire="summer"),
        dict(vehicle_mass_kg=0),
        dict(vehicle_mass_kg=inf),
        dict(ground_clearance_mm=-1),
        dict(ground_clearance_mm=nan),
        dict(model=" "),
        dict(vehicle_mass_kg=True),
    ],
)
def test_invalid_vehicle(kwargs):
    with pytest.raises(ValueError):
        replace(BASE, **kwargs)


@pytest.mark.parametrize("args", [(-0.1, 0.1), (1.01, 0.1), (nan, 0), (0.5, -0.1), (0.5, 0.1, -2)])
def test_invalid_parameters(args):
    with pytest.raises(ValueError):
        Assumptions(*args)


def test_unknown_properties_and_reused_tire():
    tire = TireConfiguration("winter", "snow_chains")
    v = VehicleConfiguration("unknown", "unknown", tire, manufacturer="Example", model="A")
    assert v.vehicle_mass_kg is None and v.tire is tire
    r = dynamics(v, fixed_friction(0.2), Assumptions(0.8, 0.02), 12, 0, 5, snow_depth_cm=12)
    assert r["normalized_traction_margin"] == pytest.approx(0.02)
    assert r["snow_depth_mm"] == 120
    for field in (
        "normal_force_n",
        "available_traction_force_n",
        "snow_clearance_ratio",
        "remaining_clearance_mm",
    ):
        assert isnan(r[field])


def test_clearance_is_geometric():
    assert clearance(12, 100)["remaining_clearance_mm"] == -20
    assert clearance(12, 100)["snow_clearance_ratio"] == 1.2
    assert isnan(clearance(None, 100)["snow_depth_mm"])
    with pytest.raises(ValueError):
        clearance(-1, 120)


def test_custom_presets_and_resistance():
    v = synthetic_vehicle("van", "four_wd", "winter", presets={"van": (1600, 170)})
    p = synthetic_assumptions(v, "concrete", "slush", utilization={"four_wd": 0.55})
    assert v.vehicle_mass_kg == 1600 and p.traction_utilization == 0.55 and p.crr > 0
    assert synthetic_assumptions(v, "sand", "dry").crr is None
