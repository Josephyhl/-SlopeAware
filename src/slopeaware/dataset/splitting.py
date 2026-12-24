import numpy as np


def assignments(parents, fractions, seed):
    unique = sorted(set(parents))
    order = np.random.default_rng(np.random.SeedSequence([seed, 91])).permutation(unique)
    a, b = np.rint(np.cumsum(fractions[:2]) * len(unique)).astype(int)
    return {
        str(key): "train" if i < a else "validation" if i < b else "test"
        for i, key in enumerate(order)
    }


def check_isolation(table):
    for key in (
        "road_id",
        "parent_id",
        "geometry_id",
        "geometry_hash",
        "weather_id",
        "weather_hash",
    ):
        if table.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"Cross-split overlap in {key}")
