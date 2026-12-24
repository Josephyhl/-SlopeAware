import argparse
from pathlib import Path

from slopeaware.dataset.checkpoint import read


def options(*, training=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/ml_baseline.json"))
    if training:
        parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = read(args.config)
    if (
        cfg["workers"] < 1
        or cfg["bootstrap"] < 1000
        or cfg["permutations"] < 5
        or cfg["repetitions"] < 30
    ):
        raise ValueError("Invalid execution budget")
    return (cfg, args.resume) if training else cfg
