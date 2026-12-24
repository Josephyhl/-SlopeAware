from dataclasses import replace
from math import atan, cos, inf, isnan, sin

import pandas as pd
import pytest

from slopeaware.simulation.snow_resistance import BACKGROUND, CLIMB, DEPTH, UNDER, point, snow
from slopeaware.simulation.vehicle import BASE, fixed_friction, winter_road, winter_run
from slopeaware.vehicle.dynamics import dynamics, hill_start
from slopeaware.vehicle.forces import G
from slopeaware.vehicle.parameters import synthetic_assumptions
from slopeaware.vehicle.snow_resistance import SnowModel


def test_no_overlap():
    effective = synthetic_assumptions(BASE, "asphalt", "fresh_snow")
    for model in (DEPTH, UNDER, SnowModel("constant")):
        with pytest.raises(ValueError):
            dynamics(
                BASE, fixed_friction(0.2), effective, 12, 0, 5, state=snow(20), snow_model=model
            )
    with pytest.raises(ValueError):
        replace(effective, snow_resistance_n=1)
    manual = replace(BACKGROUND, snow_resistance_n=200)
    for model in (DEPTH, SnowModel(), SnowModel("evidence_only")):
        with pytest.raises(ValueError):
            model.validate_strategy(manual)
    for params, model in ((effective, SnowModel()), (manual, SnowModel("constant"))):
        old = dynamics(BASE, fixed_friction(0.2), params, 12, 0, 5, state=snow(10))
        new = dynamics(
            BASE, fixed_friction(0.2), params, 12, 0, 5, state=snow(10), snow_model=model
        )
        for key in old:
            assert old[key] == new[key]


def test_grade_equilibrium():
    for depth, grade in ((0, 14), (5, 13), (10, 12), (15, 11), (20, 10), (30, 8)):
        result = point(depth)
        assert result["theoretical_grade_pct"] == pytest.approx(grade)
        lo, hi = 0, 1
        for _ in range(55):
            mid = (lo + hi) / 2
            theta = atan(mid)
            normal = 1500 * G * cos(theta)
            resistance = 1500 * G * sin(theta) + normal * (0.02 + 0.02 * depth / 10)
            if 0.2 * 0.8 * normal > resistance:
                lo = mid
            else:
                hi = mid
        assert 100 * lo == pytest.approx(grade)
        assert point(depth, grade=grade)["normalized_traction_margin"] == 0
    fixed = point(constant_n=200)
    assert point(grade=fixed["theoretical_grade_pct"], constant_n=200)["net_traction_margin_n"] == 0


def test_compaction_separates_friction():
    fresh, packed, mixed = (point(12), point(0, 4), point(6, 2))
    assert fresh["available_traction_force_n"] == packed["available_traction_force_n"]
    assert fresh["snow_resistance_n"] > mixed["snow_resistance_n"] > packed["snow_resistance_n"]
    assert point(12, registry=True)["mu_traction"] != point(0, 4, registry=True)["mu_traction"]
    assert isnan(point(6, 2, registry=True)["available_traction_force_n"])


def test_force_balance_and_start():
    f = fixed_friction(0.2)
    model = replace(UNDER, start_factor=0.5)
    args = BASE, f, BACKGROUND
    kw = dict(state=snow(20), snow_model=model)
    r = dynamics(*args, 12, 0, 5, **kw)
    assert r["total_resistance_n"] == pytest.approx(
        sum(
            r[k]
            for k in (
                "grade_resistance_n",
                "rolling_resistance_n",
                "snow_displacement_resistance_n",
                "undercarriage_resistance_n",
            )
        )
    )
    assert r["available_traction_force_n"] == point(0)["available_traction_force_n"]
    assert r["combined_utilization"] > point(0)["combined_utilization"]
    assert dynamics(*args, 12, 0, 0, **kw)["snow_resistance_n"] == 0
    stop = hill_start(*args, CLIMB, 0, **kw)
    assert stop["hill_start_snow_resistance_n"] == pytest.approx(0.5 * r["snow_resistance_n"])
    assert stop["hill_start_margin_normalized"] == pytest.approx(
        0.02 - 0.5 * r["normalized_snow_resistance"]
    )
    missing = dynamics(replace(BASE, vehicle_mass_kg=None), f, BACKGROUND, 12, 0, 5, **kw)
    assert missing["normalized_traction_margin"] == r["normalized_traction_margin"]
    assert isnan(missing["snow_resistance_n"])


def test_winter_route_and_evidence():
    road = winter_road()
    _, (rows, _, route, stops) = winter_run(road, parameters=BACKGROUND, snow_model=UNDER)
    assert {round(r["total_snow_depth_cm"], 1) for r in rows} == {4, 8.8, 12}
    assert all(r["undercarriage_resistance_n"] == 0 for r in rows)
    assert route["snow_resistance_n_coverage_ratio"] == 1
    assert stops[0]["hill_start_snow_resistance_n"] > 0
    with pytest.raises(ValueError):
        winter_run(road, snow_model=DEPTH)
    with pytest.raises(ValueError):
        winter_run(road, mode="evidence_only", parameters=BACKGROUND, snow_model=DEPTH)
    _, (rows, _, route, _) = winter_run(
        road, mode="evidence_only", snow_model=SnowModel("evidence_only")
    )
    assert route["snow_resistance_n_coverage_ratio"] == 0
    assert isnan(rows[0]["total_resistance_n"])


def test_csv_round_trip(tmp_path):
    rows = [point(h, grade=-40) for h in (0, 10, 41)]
    path = tmp_path / "snow.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    loaded = pd.read_csv(path)
    assert loaded.snow_resistance_n[0] == 0
    assert loaded.snow_resistance_n[1] == pytest.approx(rows[1]["snow_resistance_n"])
    assert loaded.braking_distance_m[0] == inf
    assert isnan(loaded.braking_distance_m[2])
    assert loaded.braking_status[2] == "unknown"
