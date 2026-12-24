import numpy as np

from .parameters import Band


def sample_bands(
    bands: list[Band], samples: int = 1000, seed: int = 42, distribution: str = "uniform"
):
    """One shared synthetic percentile per trial across related intervals. Columns follow bands."""
    if type(samples) is not int or samples <= 0 or distribution not in ("uniform", "triangular"):
        raise ValueError("Invalid sample count or synthetic distribution")
    u = np.random.default_rng(seed).random(samples)
    draws = np.full((samples, len(bands)), np.nan)
    for i, band in enumerate(bands):
        lo, hi, c = band.lower_bound, band.upper_bound, band.central
        if c is None:
            continue
        width = hi - lo
        if distribution == "uniform" or width == 0:
            draws[:, i] = lo + width * u
        else:
            draws[:, i] = np.where(
                u < (c - lo) / width,
                lo + np.sqrt(u * width * (c - lo)),
                hi - np.sqrt((1 - u) * width * (hi - c)),
            )
    return draws
