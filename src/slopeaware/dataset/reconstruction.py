"""Rebuild prediction-time features from scenario manifests without simulating outcomes."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .checkpoint import atomic, now, read
from .configuration import digest
from .features import SCHEMA, SPATIAL
from .generation import prepare_features
from .pipeline import pool
from .sampling import make_plan
from .schema import SPATIAL_SURFACE


def rebuild(task):
    cfg, rows, road = task
    out = []
    for row in rows:
        try:
            out.append(dict(scenario_id=row["scenario_id"]) | prepare_features(cfg, row, road)[0])
        except Exception:
            out.append(dict(scenario_id=row["scenario_id"]))
    return out


def compare(stored, rebuilt, tolerance=1e-9):
    rows = []
    for k in SCHEMA:
        a, b = stored[k], rebuilt[k]
        if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)):
            same = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
            gap = np.nan
        else:
            a, b = a.astype(float), b.astype(float)
            gap = (a - b).abs().max()
            same = np.isclose(a, b, rtol=tolerance, atol=tolerance) | (a.isna() & b.isna())
        rows.append(dict(feature=k, mismatches=int((~same).sum()), max_abs_difference=gap))
    return pd.DataFrame(rows)


def reconstruct(source, target, workers=4):
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError("Write reconstructed features to a separate folder")
    cfg = read(source / "config.json")
    plan, roads = make_plan(cfg)
    manifest = read(source / "manifest.json")
    if (
        digest(plan) != manifest["plan_hash"]
        or (source / "scenario_manifest.csv").read_text() != pd.DataFrame(plan).to_csv(index=False)
        or read(source / "feature_schema.json") != SCHEMA
    ):
        raise ValueError("Scenario manifest or schema changed")
    groups = defaultdict(list)
    for r in plan:
        groups[r["road_id"]].append(r)
    tasks = [(cfg, rows, roads[k]) for k, rows in groups.items()]
    with pool(workers) as executor:
        chunks = map(rebuild, tasks) if executor is None else executor.map(rebuild, tasks)
        frame = pd.DataFrame([r for chunk in chunks for r in chunk])
    frame = frame.set_index("scenario_id").reindex(columns=[*SCHEMA, *SPATIAL])
    stored = pd.read_csv(source / "features.csv", index_col="scenario_id")
    frame = frame.loc[stored.index]
    present = stored.notna().any(axis=1)
    check = compare(stored[present], frame[present])
    report = dict(
        source=str(source),
        created=now(),
        scenarios=len(frame),
        compared=int(present.sum()),
        mismatched_values=int(check.mismatches.sum()),
        max_abs_difference=float(check.max_abs_difference.max()),
        matched=bool(check.mismatches.sum() == 0),
        plan_hash=manifest["plan_hash"],
    )
    atomic(target / "features.csv", frame.reset_index())
    atomic(target / "reconstruction_check.csv", check)
    atomic(target / "feature_schema.json", SPATIAL_SURFACE)
    atomic(target / "reconstruction.json", report)
    return report
