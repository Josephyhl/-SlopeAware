from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slopeaware.dataset.configuration import load_config, validate_config
from slopeaware.dataset.features import SCHEMA, pilot_inputs
from slopeaware.dataset.generation import quality, run_one
from slopeaware.dataset.pipeline import generate
from slopeaware.dataset.review import saturation, training
from slopeaware.dataset.sampling import make_plan, weather_history
from slopeaware.dataset.validation import PRIMARY, tables, validate, validate_contacts

ROOT = Path(__file__).parents[1]


@pytest.fixture
def config():
    return load_config(ROOT / "configs/dataset_pilot_v2.json")


def test_reference_isolation(config):
    with pytest.raises(ValueError):
        validate_config(config | dict(output_dir=config["reference"]))
    with pytest.raises(ValueError):
        validate_config(config | dict(name="pilot_v1"))


def test_split_and_design(config):
    rows, _ = make_plan(config)
    assert rows == make_plan(config | dict(workers=1))[0]
    m = pd.DataFrame(rows)
    assert m.groupby("parent_id").split.nunique().eq(1).all()
    assert m.geometry_hash.nunique() == 400
    assert m.split.value_counts().to_dict() == dict(train=1400, test=300, validation=300)
    train = m.split.eq("train")
    assert m.loc[train].design.value_counts().to_dict() == dict(
        diverse=630, boundary=490, challenge=210, stress=70
    )
    changed = make_plan(config | dict(training_design={"boundary": 1}))[0]
    assert [r for r in rows if r["split"] != "train"] == [
        r for r in changed if r["split"] != "train"
    ]
    focus = m[m.design == "boundary"]
    assert focus.split.eq("train").all()
    for key in ("speed_kmh", "temperature_c", "snowfall_cm", "plow_age_h"):
        assert focus[key].between(*config["boundary"][key]).all()
    assert focus.groupby("road_id").speed_kmh.nunique().eq(5).all()
    r = next(r for r in rows if r["design"] == "boundary")
    _, events, _ = weather_history(r, config)
    assert sum(e.duration_hours * e.intensity_mm_h for e in events) == pytest.approx(
        r["snowfall_cm"]
    )


def test_missing_flags():
    raw = pd.DataFrame(np.nan, index=range(2), columns=list(SCHEMA))
    raw["is_straight"] = [1, 0]
    raw["stop_sign_count"] = [0, 2]
    raw["unknown_plowing_ratio"] = [0, 1]
    x = pilot_inputs(raw)
    assert x.shape[1] == 89
    assert x.has_curve.tolist() == x.has_stop.tolist() == x.plowing_unknown.tolist() == [0, 1]
    assert x.plow_age_available.tolist() == [0, 0]
    assert "ground_clearance_mm" not in x and "vehicle_mass_kg" not in x
    assert x.min_turn_radius_m.isna().all()


@pytest.mark.parametrize(
    "name",
    [
        "design",
        "mixed_surface_policy",
        "mixed_surface_detected",
        "contact_scenarios",
        "mixed_surface_coverage_ratio",
        "boundary",
        "quality",
        "preset_mass_kg",
        PRIMARY,
    ],
)
def test_closed_columns(name):
    with pytest.raises(ValueError):
        pilot_inputs(pd.DataFrame(columns=[*SCHEMA, name]))


def test_eligibility_and_entropy(config):
    assert quality(0.5, 1800, 0.90, config) == "eligible"
    assert quality(0.5, 1799, 0.90, config) == "partial"
    assert quality(0.5, 1800, 0.89, config) == "partial"
    y = pd.Series([0, 0.1, 0.9, 1, np.nan, 0.4])
    s = saturation(y, pd.Series(["eligible"] * 4 + ["unresolved", "partial"]))
    assert s["central_count"] == 2 and s["intermediate_pct"] == 50
    assert s["entropy_bits"] == 2
    assert s["all_bins"]["unknown"] == 1
    data = {"metadata": pd.DataFrame(dict(split=["train", "test"])), "targets": y.iloc[:2]}
    assert training(data)["targets"].tolist() == [0]


def test_checkpoint_and_csv(config, tmp_path):
    cfg = config | dict(
        output_dir=str(tmp_path),
        roads=4,
        configurations=20,
        batch_size=10,
        workers=2,
        samples=30,
        minimum_evaluable=27,
    )
    generate(cfg, limit_batches=1)
    generate(cfg, resume=True)
    data = tables(tmp_path)
    assert data["diagnostics"].mixed_surface_detected.any()
    assert data["targets"][PRIMARY].dropna().between(0, 1).all()
    assert validate(tmp_path)["planned"] == 20
    batch = next((tmp_path / "batches").glob("*.json"))
    batch.write_text("broken")
    generate(cfg | dict(workers=1, mc_batch_size=7), resume=True)
    restored = tables(tmp_path)
    for key in ("targets", "metadata", "features", "scenario_manifest", "splits"):
        pd.testing.assert_frame_equal(data[key], restored[key])
    d = restored["diagnostics"]
    idx = d.index[d.mixed_surface_detected][0]
    d.loc[idx, "contact_scenarios"] = "[]"
    with pytest.raises(ValueError, match="candidate counts"):
        validate_contacts(d, cfg)


def test_incomplete_contact_reaches_route_denominator(config):
    # A fixed dirt-road training fixture with snow and ice and no dirt/ice record.
    plan, roads = make_plan(config)
    row = plan[62]
    assert row["split"] == "train" and row["material"] == "dirt"
    road = roads[row["road_id"]]
    original = run_one(config | dict(contact={}), row, road)
    assert original["metadata"]["quality"] == "unresolved"
    assert np.isnan(original["targets"][PRIMARY])
    sample = run_one(config, row, road)
    assert sample["metadata"]["quality"] == "partial"
    diag = sample["diagnostics"]
    assert diag["unsupported_candidate_count"] == 1
    assert diag["mixed_surface_coverage_ratio"] == pytest.approx(0.5)
    assert 900 < diag["route_evaluable_sample_count"] < 1100
    assert diag["route_unknown_sample_count"] + diag["route_evaluable_sample_count"] == 2000
    pd.testing.assert_series_equal(pd.Series(original["features"]), pd.Series(sample["features"]))
