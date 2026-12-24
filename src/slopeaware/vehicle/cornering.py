from math import hypot, inf, isnan, nan, sqrt

import numpy as np

from .configuration import number


def lateral_acceleration(speed_mps, curvature_per_m):
    return number(speed_mps, minimum=0) ** 2 * abs(number(curvature_per_m))


def utilization(demand, limit):
    if isinstance(demand, np.ndarray):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((demand == 0) & (limit == 0), 0.0, abs(demand) / limit)
    if isnan(demand) or isnan(limit):
        return nan
    if demand == 0:
        return 0.0
    return abs(demand) / limit if limit else inf


def combined_utilization(longitudinal, lateral):
    if isinstance(longitudinal, np.ndarray):
        return np.hypot(longitudinal, lateral)
    if min(longitudinal, lateral) < 0:
        raise ValueError("Expected utilization magnitudes")
    return hypot(longitudinal, lateral)


def remaining_capacity(limit, other_use, demand):
    """Additional same-direction force after reserving capacity for the other axis."""
    if any(isnan(x) for x in (limit, other_use, demand)):
        return nan
    return max(0.0, limit * sqrt(max(0.0, 1 - other_use**2)) - abs(demand))
