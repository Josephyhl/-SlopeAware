from enum import IntEnum

import numpy as np

from slopeaware.vehicle.configuration import number


class State(IntEnum):
    NOT_APPLICABLE = -2
    UNKNOWN = -1
    WITHIN_CONSTRAINT = 0
    EXCEEDED = 1


ROAD = ("traction", "braking", "cornering", "combined")
PHYSICAL = (*ROAD, "hill_start")
CATEGORIES = (*PHYSICAL, "clearance", "no_finite_stop")


def classify(value, applicable=True, tolerance=1e-12):
    """Positive values above tolerance represent excess demand."""
    number(tolerance, minimum=0)
    value = np.asarray(value, float)
    codes = np.where(
        applicable,
        np.where(np.isnan(value), State.UNKNOWN, value > tolerance),
        State.NOT_APPLICABLE,
    ).astype(np.int8)
    return State(codes.item()) if codes.ndim == 0 else codes


def interval_states(
    demand, margin, deceleration, lateral, combined, gap, speed, grade, curve, tolerance=1e-12
):
    """Classify steady forward travel. Clearance has its own geometric tolerance of zero."""
    moving = speed > 0
    no_stop = np.where(np.isnan(deceleration), np.nan, deceleration <= 0)
    braking = classify(no_stop, moving & ((grade < 0) | (no_stop == 1)), 0.0)
    return dict(
        traction=classify(-margin, moving & np.logical_not(demand <= 0), tolerance),
        braking=braking,
        cornering=classify(lateral - 1, moving & (curve != 0), tolerance),
        combined=classify(combined - 1, moving, tolerance),
        clearance=classify(-gap, True, 0.0),
        no_finite_stop=classify(no_stop, moving, 0.0),
    )


def evaluate_interval(row, tolerance=1e-12):
    states = interval_states(
        row.get("normalized_longitudinal_demand", row["longitudinal_force_required_n"]),
        row.get("operating_traction_margin", row["normalized_traction_margin"]),
        row["braking_deceleration_mps2"],
        row["lateral_utilization"],
        row["combined_utilization"],
        row["remaining_clearance_mm"],
        row["speed_mps"],
        row["grade_pct"],
        row["curvature_per_m"],
        tolerance,
    )
    return (
        row
        | {k + "_constraint": states[k] for k in ROAD}
        | dict(
            clearance_exposure=states["clearance"],
            applicable_constraint_count=sum(states[k] != State.NOT_APPLICABLE for k in ROAD),
            unknown_constraint_count=sum(states[k] == State.UNKNOWN for k in ROAD),
            exceeded_constraint_count=sum(states[k] == State.EXCEEDED for k in ROAD),
        )
    )
