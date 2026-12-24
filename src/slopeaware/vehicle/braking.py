from math import inf, nan

from .configuration import number


def reaction_distance(speed_mps, reaction_time_s):
    return number(speed_mps, minimum=0) * number(reaction_time_s, minimum=0)


def braking_stop(speed_mps, deceleration_mps2):
    v = number(speed_mps, minimum=0)
    if deceleration_mps2 is not None:
        number(deceleration_mps2)
    if v == 0:
        distance, time, status = 0.0, 0.0, "stationary"
    elif deceleration_mps2 is None:
        distance, time, status = nan, nan, "unknown"
    elif deceleration_mps2 <= 0:
        distance, time, status = inf, inf, "no_finite_stop"
    else:
        time = v / deceleration_mps2
        distance, status = v * time / 2, "finite"
    return dict(braking_time_s=time, braking_distance_m=distance, braking_status=status)
