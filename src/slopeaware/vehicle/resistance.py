from math import nan

from .configuration import number


def rolling_resistance(normal_force_n, crr, speed_mps, *, impending_forward=False):
    """Positive resistance opposes forward travel. Rest has no assigned rolling direction."""
    number(normal_force_n, minimum=0)
    number(speed_mps, minimum=0)
    if crr is not None:
        number(crr, minimum=0)
    if not speed_mps and not impending_forward:
        return 0.0
    return nan if crr is None else crr * normal_force_n


def clearance(snow_depth_cm, ground_clearance_mm):
    depth = nan if snow_depth_cm is None else 10 * number(snow_depth_cm, minimum=0)
    gap = nan if ground_clearance_mm is None else number(ground_clearance_mm)
    if gap <= 0:
        raise ValueError("Clearance must be positive")
    return dict(
        snow_depth_mm=depth,
        ground_clearance_mm=gap,
        snow_clearance_ratio=depth / gap,
        remaining_clearance_mm=gap - depth,
    )
