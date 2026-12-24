from math import hypot, nan

from .configuration import number
from .forces import G


def maximum_grade_pct(mu_traction, utilization, crr, *, snow_resistance_n=0.0, mass_kg=None):
    """Largest steady nonnegative grade. NaN if unavailable or flat travel is infeasible."""
    for x in (mu_traction, utilization, crr, snow_resistance_n):
        if x is not None:
            number(x, minimum=0)
    if mass_kg is not None and number(mass_kg) <= 0:
        raise ValueError("Mass must be positive")
    if utilization is not None and utilization > 1:
        raise ValueError("Utilization exceeds one")
    if None in (mu_traction, utilization, crr, snow_resistance_n):
        return nan
    slope = mu_traction * utilization - crr
    if not snow_resistance_n:
        return 100 * max(0.0, slope) if slope >= -1e-12 else nan
    if mass_kg is None:
        return nan
    drag = snow_resistance_n / (mass_kg * G)
    if slope < drag:
        return nan
    lo, hi = 0.0, slope
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid + drag * hypot(1, mid) > slope:
            hi = mid
        else:
            lo = mid
    return 100 * lo
