from dataclasses import replace
from math import inf, isnan

import pytest

from slopeaware.simulation.vehicle import BASE, UTILIZATIONS, fixed_friction, stop_controls
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.dynamics import dynamics
from slopeaware.vehicle.traction import maximum_grade_pct


def test_traction_equilibrium():
    for eta, expected in zip(UTILIZATIONS, [6, 8, 12, 14, 18], strict=True):
        r = dynamics(BASE, fixed_friction(0.2), Assumptions(eta, 0.02), 12, 0, 5)
        assert r["theoretical_grade_pct"] == pytest.approx(expected)
        assert r["normalized_traction_margin"] == pytest.approx((expected - 12) / 100)
        assert r["available_traction_force_n"] == pytest.approx(eta * r["maximum_traction_force_n"])
        if eta == 0.7:
            assert r["net_traction_margin_n"] == 0


def test_mass_scaling():
    def run(m):
        return dynamics(
            replace(BASE, vehicle_mass_kg=m), fixed_friction(0.2), Assumptions(0.8, 0.02), 12, 0, 5
        )

    reference = run(1000)
    for mass in (1500, 2000):
        r = run(mass)
        for key in ("normal_force_n", "grade_resistance_n", "available_traction_force_n"):
            assert r[key] == pytest.approx(reference[key] * mass / 1000)
        for key in (
            "normalized_traction_margin",
            "theoretical_grade_pct",
            "maximum_longitudinal_acceleration_mps2",
        ):
            assert r[key] == reference[key]


def test_flat_infeasible_and_zero_utilization():
    assert isnan(maximum_grade_pct(0.01, 0.5, 0.02))
    assert maximum_grade_pct(0.02, 1, 0.02) == 0
    assert (
        dynamics(BASE, fixed_friction(0.2), Assumptions(0, 0.02), 12, 0, 5)["required_traction_mu"]
        == inf
    )
    assert (
        dynamics(BASE, fixed_friction(0.2), Assumptions(0, 0.02), -12, 0, 5)["required_traction_mu"]
        == 0
    )


def test_added_snow_force():
    grade = maximum_grade_pct(0.2, 0.8, 0.02, snow_resistance_n=200, mass_kg=1500)
    assert 0 < grade < 14
    for force in (200, None):
        r = dynamics(BASE, fixed_friction(0.2), Assumptions(0.8, 0.02, force), grade, 0, 5)
        if force:
            assert r["net_traction_margin_n"] == 0
        else:
            assert isnan(r["normalized_traction_margin"])
    assert isnan(maximum_grade_pct(0.2, 0.8, 0.02, snow_resistance_n=200))


def test_stops_and_transmission():
    g, h = stop_controls()
    assert (g["distance_m"], h["distance_m"]) == (320, 200)
    assert g["hill_start_grade_pct"] == pytest.approx(12)
    assert h["hill_start_grade_pct"] == 0
    assert g["hill_start_required_force_n"] > h["hill_start_required_force_n"]
    assert g["hill_start_required_mu"] == pytest.approx(0.175)
    assert h["hill_start_margin_normalized"] == pytest.approx(0.14)
    for transmission in ("manual", "automatic"):
        r = dynamics(
            replace(BASE, transmission=transmission),
            fixed_friction(0.2),
            Assumptions(0.8, 0.02),
            12,
            0,
            0,
            impending_forward=True,
        )
        assert r["net_traction_margin_n"] == pytest.approx(g["hill_start_margin_n"])
