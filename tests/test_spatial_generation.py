import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slopeaware.dataset.checkpoint import read
from slopeaware.dataset.configuration import digest, load_config
from slopeaware.dataset.features import FULL_SCHEMA, SCHEMA, SPATIAL
from slopeaware.dataset.generation import initial_states, local_weather, prepare_features
from slopeaware.dataset.pipeline import generate
from slopeaware.dataset.sampling import in_patch, make_plan, surface_profile, weather_history
from slopeaware.dataset.splitting import check_isolation
from slopeaware.dataset.validation import validate
from slopeaware.risk.diagnostics import DEFAULT_FEATURES
from slopeaware.surface.simulation import simulate_route

ROOT = Path(__file__).parents[1]


def tiny():
    cfg = load_config(ROOT / "configs/dataset_large_v1.json")
    return cfg | dict(roads=10, per_road=2, configurations=20, samples=17, minimum_evaluable=12)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("large") / "tiny"
    generate(tiny() | dict(workers=1, output_dir=str(folder), batch_size=8))
    return folder


def spatial_rows(cfg, mechanism=None):
    plan, roads = make_plan(cfg)
    rows = [r for r in plan if r["design"] == "spatial"]
    return [r for r in rows if mechanism in (None, r["patch_mechanism"])], roads


def test_patch_plan_is_reproducible_and_bounded():
    cfg = tiny() | dict(roads=40, configurations=80)
    a, _ = make_plan(cfg)
    b, _ = make_plan(cfg)
    assert digest(a) == digest(b)
    rows = [r for r in a if r["design"] == "spatial"]
    assert rows and all(r["split"] == "train" for r in rows)
    for r in rows:
        spans = json.loads(r["surface_patches"])
        assert all(0 <= lo < hi <= r["length_m"] for lo, hi in spans)
        assert all(x[1] < y[0] for x, y in zip(spans, spans[1:]))
        assert 0 < r["patch_coverage"] <= 0.95 + 1e-9


@pytest.mark.parametrize("mechanism", ["seep", "shelter", "shade", "maintenance"])
def test_partial_surfaces_conserve_water(mechanism):
    cfg = tiny() | dict(roads=80, configurations=160)
    rows, roads = spatial_rows(cfg, mechanism)
    row = rows[0]
    weather, events, _ = weather_history(row, cfg)
    surface, _ = surface_profile(row, roads[row["road_id"]][2], weather, events)
    edges = {e for lo, hi in json.loads(row["surface_patches"]) for e in (lo, hi)}
    starts = {s.start_distance_m for s in surface.intervals}
    assert edges - {row["length_m"]} <= starts
    end = weather.timestamp[-1]
    histories = simulate_route(
        surface,
        weather,
        end,
        initial_states(row, surface, weather),
        local_weather=local_weather(row, surface, weather),
    )
    for steps in histories.values():
        assert all(abs(s.water_mass_balance_error_mm) < 1e-8 for s in steps[1:])
    inside = [in_patch(row, s.start_distance_m, s.end_distance_m) for s in surface.intervals]
    assert any(inside) and not all(inside)


def test_seep_and_shelter_create_local_conditions():
    cfg = tiny() | dict(roads=200, configurations=400)
    for mechanism, key in (
        ("seep", "estimated_icy_ratio"),
        ("shelter", "estimated_snow_covered_ratio"),
    ):
        rows, roads = spatial_rows(cfg, mechanism)
        values = [prepare_features(cfg, r, roads[r["road_id"]])[0][key] for r in rows[:30]]
        assert any(0 < v < 1 for v in values), mechanism


def test_spatial_feature_export(dataset):
    cfg = load_config(dataset / "config.json")
    assert read(dataset / "feature_schema.json") == FULL_SCHEMA
    features = pd.read_csv(dataset / "features.csv", index_col="scenario_id")
    assert list(features) == list(FULL_SCHEMA) and len(FULL_SCHEMA) == len(SCHEMA) + len(SPATIAL)
    meta = pd.read_csv(dataset / "metadata.csv", index_col="scenario_id")
    patch = [k for k in meta if k.startswith("patch_") or k == "surface_patches"]
    assert patch and not set(patch) & set(features) and not set(patch) & DEFAULT_FEATURES
    labels = [pd.read_csv(f, index_col="scenario_id") for f in sorted(dataset.glob("labels_*.csv"))]
    joined = pd.concat(labels)
    assert sorted(joined.index) == sorted(meta.index) and joined.index.is_unique
    for f in dataset.glob("labels_*.csv"):
        split = f.stem.removeprefix("labels_")
        ids = pd.read_csv(f).scenario_id
        assert meta.loc[ids, "split"].eq(split).all()
    assert validate(dataset)["planned"] == cfg["configurations"]


def test_group_isolation(dataset):
    meta = pd.read_csv(dataset / "metadata.csv")
    check_isolation(meta)
    assert meta.loc[meta.split != "train", "design"].isin(["diverse", "challenge", "stress"]).all()
    assert meta.groupby("geometry_hash").road_id.nunique().eq(1).all()
    for key in ("weather_hash", "physical_hash"):
        assert not meta[key].dropna().duplicated().any()


def test_reference_rows_unchanged():
    cfg = tiny()
    plan, roads = make_plan(cfg)
    row = next(r for r in plan if r["design"] != "spatial")
    weather, events, _ = weather_history(row, cfg)
    surface, _ = surface_profile(row, roads[row["road_id"]][2], weather, events)
    assert local_weather(row, surface, weather) == {}
    states = initial_states(row, surface, weather)
    assert all(
        s.liquid_water_mm == 0 and s.parameters.drainage_per_hour == 0.5 for s in states.values()
    )
    assert len(surface.intervals) == (
        2 if row["material"] in ("asphalt_gravel", "asphalt_dirt") else 1
    )
    assert np.isfinite(prepare_features(cfg, row, roads[row["road_id"]])[0]["steep_ice_distance_m"])
