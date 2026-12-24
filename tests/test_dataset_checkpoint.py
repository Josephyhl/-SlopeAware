from pathlib import Path

import pandas as pd
import pytest

from slopeaware.dataset import generation
from slopeaware.dataset.checkpoint import read
from slopeaware.dataset.configuration import load_config
from slopeaware.dataset.pipeline import generate
from slopeaware.dataset.validation import tables, validate


@pytest.fixture
def config(tmp_path):
    return load_config(Path(__file__).parents[1] / "configs/dataset_pilot.json") | dict(
        name="tiny",
        output_dir=str(tmp_path),
        roads=2,
        configurations=4,
        per_road=2,
        workers=1,
        batch_size=2,
        samples=10,
        minimum_evaluable=9,
    )


def test_resume_and_recover(config, tmp_path, monkeypatch):
    progress = tmp_path / "checkpoints/progress.json"
    generate(config, limit_batches=1)
    assert len(read(progress)["pending"]) == 2
    existing = next((tmp_path / "batches").glob("*.json"))
    before = existing.stat().st_mtime_ns
    generate(config | dict(batch_size=1), resume=True)
    assert existing.stat().st_mtime_ns == before
    assert len(read(progress)["completed"]) == 4
    original = tables(tmp_path)
    existing.write_text('{"interrupted":')
    calls = []
    run = generation.run_one

    def track(c, row, road):
        calls.append(row["scenario_id"])
        return run(c, row, road)

    monkeypatch.setattr(generation, "run_one", track)
    generate(config, resume=True)
    assert len(calls) == 2 and existing.name in read(progress)["invalid_batches"]
    generate(config, resume=True)
    assert len(calls) == 2
    for name in ("features", "targets", "metadata", "splits"):
        pd.testing.assert_frame_equal(original[name], tables(tmp_path)[name])
    with pytest.raises(ValueError, match="changed"):
        generate(config | dict(seed=9), resume=True)


def test_retry(config, tmp_path, monkeypatch):
    run = generation.run_one

    def fail(c, row, road):
        if row["scenario_id"].endswith("s000"):
            raise ValueError("fixture failure")
        return run(c, row, road)

    monkeypatch.setattr(generation, "run_one", fail)
    report = generate(config)
    assert report["quality"]["failed"] == 2
    assert len(pd.read_csv(tmp_path / "failed_scenarios.csv")) == 2
    monkeypatch.setattr(generation, "run_one", run)
    generate(config, resume=True, retry=True)
    assert validate(tmp_path)["quality"]["failed"] == 0
    assert len(tables(tmp_path)["targets"]) == 4


def test_corrupt_csv(config, tmp_path):
    report = generate(config)
    assert report["planned"] == 4 and "missing_pct" in report
    y = tables(tmp_path)["targets"]
    y.iloc[0, 0] = 1.2
    y.to_csv(tmp_path / "targets.csv")
    with pytest.raises(ValueError, match="target"):
        validate(tmp_path)
