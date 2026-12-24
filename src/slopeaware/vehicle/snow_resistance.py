from dataclasses import dataclass
from math import isfinite, isnan, nan
from typing import Literal

from slopeaware.surface.state import SurfaceState

from .configuration import Assumptions, number
from .resistance import clearance


@dataclass(frozen=True)
class SnowModel:
    mode: Literal["disabled", "constant", "synthetic_depth", "evidence_only"] = "disabled"
    reference_cm: float = 10
    k_fresh: float = 0.02
    k_packed: float = 0.015
    p_fresh: float = 1
    p_packed: float = 1
    k_underbody: float = 0
    p_underbody: float = 1
    max_depth_cm: float = 40
    start_factor: float = 1
    spread: float = 0.25

    def __post_init__(self):
        if self.mode not in ("disabled", "constant", "synthetic_depth", "evidence_only"):
            raise ValueError("Invalid snow mode")
        for value in (
            self.reference_cm,
            self.p_fresh,
            self.p_packed,
            self.p_underbody,
            self.max_depth_cm,
        ):
            if number(value) <= 0:
                raise ValueError("Depth scales and exponents must be positive")
        for value in (self.k_fresh, self.k_packed, self.k_underbody, self.start_factor):
            number(value, minimum=0)
        if number(self.spread, minimum=0) > 1:
            raise ValueError("Invalid scenario spread")
        if self.k_underbody and self.mode != "synthetic_depth":
            raise ValueError("Underbody interaction requires synthetic depth mode")

    def validate_strategy(self, params: Assumptions):
        if self.mode != "disabled" and params.rolling_basis != "background":
            raise ValueError("Explicit snow requires background rolling resistance")
        if self.mode != "constant" and params.snow_resistance_n not in (0, None):
            raise ValueError("Constant resistance cannot overlap another strategy")


@dataclass(frozen=True)
class SnowResistanceEstimate:
    fresh_snow_depth_cm: float | None
    packed_snow_depth_cm: float | None
    total_snow_depth_cm: float | None
    fresh_snow_swe_mm: float | None
    packed_snow_swe_mm: float | None
    ground_clearance_mm: float | None
    density_kg_m3: float
    snow_clearance_ratio: float
    clearance_excess_mm: float
    snow_displacement_resistance_n: float
    undercarriage_resistance_n: float
    total_additional_snow_resistance_n: float
    normalized_snow_resistance: float
    lower_scenario_bound_n: float
    upper_scenario_bound_n: float
    parameter_source: str
    calibration_status: str
    uncertainty_reason: str


def bulk_density(state: SurfaceState):
    depth = state.total_snow_depth_cm
    return (state.fresh_snow_swe_mm + state.packed_snow_swe_mm) * 100 / depth if depth else nan


def estimate_snow(
    state: SurfaceState | None,
    normal_force_n: float | None,
    ground_clearance_mm: float | None,
    model: SnowModel = SnowModel(),
    *,
    constant_n: float | None = None,
    impending_forward=False,
) -> SnowResistanceEstimate:
    if normal_force_n is not None and number(normal_force_n) <= 0:
        raise ValueError("Normal force must be positive")
    if constant_n is not None:
        number(constant_n, minimum=0)
        if constant_n and model.mode != "constant":
            raise ValueError("Unexpected constant snow force")
    normal = normal_force_n if normal_force_n is not None else nan
    depth = state.total_snow_depth_cm if state else None
    geometry = clearance(depth, ground_clearance_mm)
    ratio = geometry["snow_clearance_ratio"]
    excess = max(-geometry["remaining_clearance_mm"], 0.0)
    displacement = underbody = coefficient = nan
    source, status, reason = model.mode, "unknown", ""
    spread = 0.0
    if model.mode == "disabled":
        displacement = underbody = coefficient = 0.0
        status = "disabled"
    elif model.mode == "constant":
        underbody = 0.0
        status = "supplied"
        if constant_n is None:
            reason = "missing constant force"
        else:
            displacement = constant_n
            coefficient = constant_n / normal if constant_n else 0.0
    elif model.mode == "evidence_only":
        reason = "no applicable calibrated snow record"
    else:
        status = "synthetic"
        spread = model.spread
        if depth is None:
            reason = "missing snow stores"
        elif depth > model.max_depth_cm:
            reason = "outside configured depth range"
        else:
            factor = model.start_factor if impending_forward else 1.0
            fresh = state.fresh_snow_depth_cm / model.reference_cm
            packed = state.packed_snow_depth_cm / model.reference_cm
            try:
                c = factor * (
                    model.k_fresh * fresh**model.p_fresh + model.k_packed * packed**model.p_packed
                )
                u = (
                    factor * model.k_underbody * max(ratio - 1, 0.0) ** model.p_underbody
                    if model.k_underbody
                    else 0.0
                )
            except OverflowError as exc:
                raise ValueError("Snow power overflow") from exc
            if not isfinite(c) or (not isfinite(u) and not isnan(ratio)):
                raise ValueError("Nonfinite snow coefficient")
            displacement = c * normal if c else 0.0
            underbody = u * normal if u else 0.0
            coefficient = c + u
            reason = "synthetic parameter spread"
            if isnan(u):
                reason = "missing clearance"
            elif isnan(normal) and coefficient:
                reason = "missing normal force"
    total = displacement + underbody
    if total == float("inf") or total * (1 + spread) == float("inf"):
        raise ValueError("Snow force overflow")
    return SnowResistanceEstimate(
        state.fresh_snow_depth_cm if state else None,
        state.packed_snow_depth_cm if state else None,
        depth,
        state.fresh_snow_swe_mm if state else None,
        state.packed_snow_swe_mm if state else None,
        ground_clearance_mm,
        bulk_density(state) if state else nan,
        ratio,
        excess,
        displacement,
        underbody,
        total,
        coefficient,
        total * (1 - spread),
        total * (1 + spread),
        source,
        status,
        reason,
    )
