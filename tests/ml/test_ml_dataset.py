import numpy as np
import pandas as pd
import pytest

from slopeaware.ml.dataset import eligible, load, prepare


def test_joins_and_holdout(folder):
    data = load(folder)
    assert set(data) == {"train", "validation"}
    a, b = data["train"], data["validation"]
    assert len(a.x) == 8 and len(b.x) == 4
    assert a.y.loc["s2"] == 0 and a.y.loc["s3"] == 1
    assert a.y.index.equals(a.x.index)
    assert not set(a.meta.parent_id) & set(b.meta.parent_id)
    assert 99 not in b.y.values


@pytest.mark.parametrize("file", ["features", "metadata", "diagnostics", "targets", "splits"])
def test_duplicate_key(folder, file):
    p = folder / f"{file}.csv"
    t = pd.read_csv(p)
    pd.concat([t, t.head(1)]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Nonunique"):
        load(folder)


def test_orphan(folder):
    p = folder / "features.csv"
    pd.read_csv(p).iloc[1:].to_csv(p, index=False)
    with pytest.raises(ValueError, match="Unmatched"):
        load(folder)


def test_thresholds():
    y = pd.Series([0, 1, 0.4, 0.7, np.nan, np.inf])
    d = pd.DataFrame(
        dict(
            route_evaluable_sample_count=[1800, 2000, 1799, 1900, 2000, 2000],
            route_coverage_ratio=[0.9, 1, 0.91, 0.89, 1, 1],
        )
    )
    assert eligible(y, d).tolist() == [True, True, False, False, False, False]


def test_pilot_immutable(folder):
    with pytest.raises(ValueError, match="read-only"):
        prepare(folder / "pilot_v2")


def test_pilot_id_overlap(folder):
    current = folder / "medium_v2"
    current.mkdir()
    metadata = pd.read_csv(folder / "metadata.csv")
    metadata.to_csv(current / "metadata.csv", index=False)
    for name in ("pilot_v1", "pilot_v2"):
        pilot = folder / name
        pilot.mkdir()
        prior = metadata.iloc[:1].copy()
        for key in ("parent_id", "geometry_hash", "weather_hash", "physical_hash"):
            prior[key] = "different"
        prior.to_csv(pilot / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="'scenario_id': 1"):
        prepare(current)
