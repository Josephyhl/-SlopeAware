import hashlib
import platform
from importlib.metadata import distributions
from pathlib import Path

import joblib

from slopeaware.dataset.checkpoint import atomic, read


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(folder):
    versions = {d.metadata["Name"]: d.version for d in distributions()}
    atomic(
        folder / "dependency_versions.json",
        dict(python=platform.python_version(), platform=platform.platform(), packages=versions),
    )
    (folder / "requirements.lock").write_text(
        "".join(f"{k}=={v}\n" for k, v in sorted(versions.items()) if k.lower() != "slopeaware")
    )


def save_model(pipeline, path):
    tmp = path.with_suffix(".tmp")
    joblib.dump(pipeline, tmp)
    tmp.replace(path)
    return dict(bytes=path.stat().st_size, sha256=checksum(path))


def trusted_path(cfg, name):
    folder = Path(cfg["artifacts"])
    info = read(folder / "model_manifest.json")[name]
    path = folder / (name + ".joblib")
    if checksum(path) != info["sha256"]:
        raise ValueError("Model files changed")
    return path
