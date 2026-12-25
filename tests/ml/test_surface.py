from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slopeaware.dataset.checkpoint import atomic, read
from slopeaware.dataset.configuration import load_config
from slopeaware.dataset.features import SPATIAL, extract
from slopeaware.dataset.pipeline import generate
from slopeaware.dataset.reconstruction import reconstruct
from slopeaware.dataset.sampling import make_plan, surface_profile, weather_history
from slopeaware.ml.cross_validation import sample
from slopeaware.ml.dataset import COLUMNS, validate_inputs
from slopeaware.ml.models import selection
from slopeaware.ml.surface import designs
from slopeaware.risk.diagnostics import DEFAULT_FEATURES, FEATURE_ROLES
from slopeaware.roads.attributes import RoadInterval, SurfaceProfile
from slopeaware.simulation.geometry import generate_geometry
from slopeaware.simulation.weather import START
from slopeaware.surface.features import surface_state_features
from slopeaware.surface.state import SurfaceState
from slopeaware.terrain.profile import RoadProfile


def pilot(**kw):
    return load_config(Path(__file__).parents[2] / "configs/dataset_pilot.json") | kw


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data") / "tiny"
    generate(
        pilot(
            roads=2,
            per_road=2,
            configurations=4,
            samples=17,
            minimum_evaluable=12,
            workers=1,
            output_dir=str(folder),
        )
    )
    return folder


def test_exact_spatial_alignment():
    road = SurfaceProfile(
        100, (RoadInterval(0, 33.25, "gravel"), RoadInterval(33.25, 80, "dirt")), (0, 33.25, 50, 80)
    )
    p = RoadProfile([0, 40, 60, 100], [0, 0, 3, -1])
    g = generate_geometry(
        "sharp_curve", road_length_m=100, turn_radius_m=40, turn_angle_deg=np.rad2deg(100 / 40)
    )
    states = {0: SurfaceState.dry(START, 0), 33.25: SurfaceState(START, 0, 1, 0, 0, 1)}
    _, r = surface_state_features(road, p, g, states)
    # Ice starts mid-interval at 33.25 m; steep grades start at 40 m and end at 80 m.
    assert r["steep_uphill_ice_distance_m"] == r["steep_uphill_snow_distance_m"] == 20
    assert r["steep_downhill_ice_distance_m"] == r["steep_downhill_snow_distance_m"] == 20
    assert r["max_grade_on_ice_pct"] == pytest.approx(15)
    assert r["max_curvature_on_ice_per_m"] == pytest.approx(1 / 40)
    assert r["max_curvature_on_snow_per_m"] == r["max_curvature_on_ice_per_m"]
    dry = {a: SurfaceState.dry(START, 0) for a in (0, 33.25)}
    _, clear = surface_state_features(road, p, g, dry)
    assert clear["steep_ice_distance_m"] == 0 and np.isnan(clear["max_curvature_on_ice_per_m"])


def test_feature_eligibility(matrix):
    private = {*FEATURE_ROLES["latent"], *FEATURE_ROLES["diagnostic"]}
    assert set(SPATIAL) <= DEFAULT_FEATURES and private.isdisjoint(SPATIAL)
    assert not any(w in k for k in SPATIAL for w in ("mu_", "friction", "exceed", "margin"))
    extra = pd.concat([matrix, pd.DataFrame(0.0, matrix.index, list(SPATIAL))], axis=1)
    assert list(validate_inputs(extra, SPATIAL)) == [*COLUMNS, *SPATIAL]
    assert selection(validate_inputs(extra, SPATIAL))
    with pytest.raises(ValueError):
        validate_inputs(extra, SPATIAL[:3])
    with pytest.raises(ValueError):
        validate_inputs(extra.assign(route_exceedance_rate=0.5).copy(), SPATIAL)
    with pytest.raises(ValueError):
        selection(extra[[*SPATIAL, *COLUMNS]])
    d = designs()
    assert d["A"] == COLUMNS and set(d["B"]) - set(d["A"]) == set(SPATIAL)
    assert "total_snowfall_cm" in d["B"] and "total_snowfall_cm" not in d["D"]
    assert set(d["D"]) == set(d["B"]) - (set(d["A"]) - set(d["C"]))


def test_reconstruction(dataset, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for f in dataset.iterdir():
        if f.is_file() and f.name != "targets.csv":
            (source / f.name).write_bytes(f.read_bytes())
    report = reconstruct(source, tmp_path / "rebuilt", workers=1)
    assert report["matched"] and report["compared"] == 4
    table = pd.read_csv(tmp_path / "rebuilt/features.csv", index_col="scenario_id")
    assert list(table) == [*read(source / "feature_schema.json"), *SPATIAL]
    stored = pd.read_csv(source / "features.csv")
    stored.loc[0, "speed_kmh"] += 1
    atomic(source / "features.csv", stored)
    assert not reconstruct(source, tmp_path / "changed", workers=1)["matched"]
    with pytest.raises(ValueError, match="separate"):
        reconstruct(source, source, workers=1)


def test_reconstruction_gate(folder, tmp_path_factory, monkeypatch):
    from slopeaware.ml.cross_validation import BASE

    monkeypatch.setitem(BASE, "results", folder)
    (folder / "targets.csv").unlink()
    ids = [f"s{i}" for i in range(2, 10)]
    pd.DataFrame(dict(scenario_id=ids, actual=0.2, model="xgboost")).to_csv(
        folder / "training_predictions.csv", index=False
    )
    table = tmp_path_factory.mktemp("surface")
    extra = pd.DataFrame(1.0, index=pd.Index(ids, name="scenario_id"), columns=list(SPATIAL))
    extra.to_csv(table / "features.csv")
    for matched in (False, True):
        atomic(table / "reconstruction.json", dict(matched=matched, source=str(folder)))
        cfg = dict(dataset=folder, surface_features=table)
        if not matched:
            with pytest.raises(ValueError, match="Reconstructed"):
                sample(cfg, "train")
    assert list(sample(cfg, "train").x) == [*COLUMNS, *SPATIAL]


def test_spatial_features_respect_cutoff():
    cfg = pilot(roads=2, per_road=2, configurations=4)
    plan, roads = make_plan(cfg)
    row = plan[0] | dict(maintenance="none", weather_family="clear_cold", material="asphalt")
    w, events, _ = weather_history(row, cfg)
    surface, _ = surface_profile(row, (), w, events)
    end = w.timestamp[-4]
    states = {s.start_distance_m: SurfaceState.dry(end, -5) for s in surface.intervals}
    features = extract(row, roads[row["road_id"]], surface, w, end, states)
    assert set(SPATIAL) <= set(features)
    with pytest.raises(ValueError, match="cutoff"):
        later = {k: SurfaceState.dry(w.timestamp[-1], -5) for k in states}
        extract(row, roads[row["road_id"]], surface, w, end, later)
