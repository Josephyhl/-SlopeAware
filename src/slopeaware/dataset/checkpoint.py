import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .configuration import digest


def now():
    return datetime.now(UTC).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {key: clean(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None if np.isnan(value) else str(value)
    return value


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf8") as f:
        if isinstance(data, pd.DataFrame):
            data.to_csv(f, index=False)
        else:
            json.dump(clean(data), f, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def save_batch(folder, key, rows):
    payload = clean(rows)
    atomic(
        folder
        / "batches"
        / f"{payload[0]['scenario_id']}-{digest([r['scenario_id'] for r in rows])[:12]}.json",
        dict(fingerprint=key, checksum=digest(payload), results=payload),
    )


def recover(folder, key, ids):
    found = {}
    bad = []
    for path in sorted((folder / "batches").glob("*.json")):
        try:
            data = read(path)
            rows = data["results"]
            if data["fingerprint"] != key or digest(rows) != data["checksum"]:
                raise ValueError("Invalid batch")
            names = [r["scenario_id"] for r in rows]
            if not names or len(names) != len(set(names)) or not set(names) <= ids:
                raise ValueError("Invalid identifiers")
        except (OSError, KeyError, ValueError, TypeError):
            bad.append(path.name)
            continue
        for row in rows:
            name = row["scenario_id"]
            if name not in found or found[name]["metadata"]["quality"] == "failed":
                found[name] = row
    return found, bad


def progress(folder, manifest, ids, results, bad):
    failed = sorted(k for k, v in results.items() if v["metadata"]["quality"] == "failed")
    atomic(
        folder / "checkpoints" / "progress.json",
        dict(
            dataset=manifest["dataset"],
            fingerprint=manifest["fingerprint"],
            completed=sorted(results.keys() - set(failed)),
            pending=sorted(ids - results.keys()),
            failed=failed,
            invalid_batches=bad,
            created=manifest["created"],
            updated=now(),
        ),
    )
