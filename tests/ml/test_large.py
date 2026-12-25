from pathlib import Path

import pandas as pd
import pytest

from slopeaware.dataset.configuration import load_config
from slopeaware.dataset.pipeline import generate
from slopeaware.ml.dataset import COLUMNS, SPATIAL
from slopeaware.ml.large import disjoint, load_split, subsets

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("large") / "tiny"
    cfg = load_config(ROOT / "configs/dataset_large_v1.json") | dict(
        roads=20,
        per_road=2,
        configurations=40,
        samples=17,
        minimum_evaluable=12,
        workers=1,
        batch_size=10,
        output_dir=str(out),
    )
    generate(cfg)
    return out


def test_split_loader_never_reads_test_labels(folder, tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir()
    for f in folder.glob("*.*"):
        if f.name not in ("labels_test.csv", "targets.csv"):
            (copy / f.name).write_bytes(f.read_bytes())
    train = load_split(copy, "train")
    assert list(train.x) == [*COLUMNS, *SPATIAL]
    assert train.meta.split.eq("train").all() and train.y.between(0, 1).all()
    with pytest.raises(ValueError, match="Reserved"):
        load_split(copy, "test")


def test_stress_overlap_is_rejected(folder):
    meta = pd.read_csv(folder / "metadata.csv")
    assert disjoint(meta.iloc[:10], meta.iloc[10:20].assign(geometry_hash="x"))["weather_hash"] == 0
    with pytest.raises(ValueError, match="overlaps"):
        disjoint(meta, meta.iloc[:1])


def test_nested_road_subsets(folder):
    train = load_split(folder, "train")
    pool = (~train.meta.design.eq("spatial")).to_numpy()
    previous = set()
    for n, idx in subsets(train, 42, 0, [5, 10, 1000], pool):
        roads = set(train.meta.parent_id.iloc[idx])
        assert len(idx) >= n and previous <= roads
        assert not train.meta.design.iloc[idx].eq("spatial").any()
        groups = train.meta.parent_id.iloc[idx].value_counts()
        assert (groups == train.meta.parent_id.value_counts().loc[groups.index]).all()
        previous = roads
