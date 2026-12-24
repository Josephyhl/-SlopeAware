from dataclasses import asdict
from math import inf, isnan, nan, sqrt

import numpy as np

from slopeaware.friction.model import FrictionEstimate
from slopeaware.roads.features import forward_grade

from .braking import braking_stop
from .configuration import Assumptions, VehicleConfiguration, number
from .cornering import combined_utilization, lateral_acceleration, remaining_capacity, utilization
from .forces import G, calculate_normal_force
from .resistance import clearance, rolling_resistance
from .snow_resistance import SnowModel, estimate_snow
from .traction import maximum_grade_pct


def _known(x):
    return nan if x is None else float(x)


def _balance(x):
    if isinstance(x, np.ndarray):
        return np.where(abs(x) < 1e-12, 0.0, x)
    return 0.0 if abs(x) < 1e-12 else x


def operating_balance(
    grade, roll, additional, eta, drive, brake, lateral, normal_per_kg, side, requested=0.0
):
    """Phase 6B force balance for a scalar or broadcast trial and interval arrays."""
    resistance = grade + roll + additional
    available = drive * eta
    margin = _balance(available - resistance)
    decel = normal_per_kg * _balance(brake + resistance)
    fx = _balance(requested / normal_per_kg + resistance)
    fy = side / normal_per_kg
    x_limit = (
        np.where(fx < 0, brake, available)
        if isinstance(fx, np.ndarray)
        else (brake if fx < 0 else available)
    )
    ux, uy = utilization(fx, x_limit), utilization(fy, lateral)
    combined = combined_utilization(ux, uy)
    return resistance, available, margin, decel, fx, fy, x_limit, ux, uy, combined


def dynamics(
    vehicle: VehicleConfiguration,
    friction: FrictionEstimate,
    parameters: Assumptions,
    grade_pct: float,
    curvature_per_m: float,
    speed_mps: float,
    *,
    requested_acceleration_mps2: float = 0.0,
    snow_depth_cm: float | None = None,
    impending_forward: bool = False,
    snow_model: SnowModel | None = None,
    state=None,
) -> dict:
    """Local instantaneous model. Normalize forces by N before converting to newtons."""
    mass = _known(vehicle.vehicle_mass_kg)
    grade = number(grade_pct) / 100
    v = number(speed_mps, minimum=0)
    requested = number(requested_acceleration_mps2)
    normal_per_kg = float(calculate_normal_force(1.0, grade_pct))
    normal = mass * normal_per_kg
    moving = v > 0 or impending_forward
    roll = rolling_resistance(1.0, parameters.crr, v, impending_forward=impending_forward)
    extra = _known(parameters.snow_resistance_n) if moving else 0.0
    additional = extra / normal if extra else 0.0
    climb_crr = parameters.crr
    climb_force = parameters.snow_resistance_n
    snow_fields = {}
    if state is not None:
        snow_depth_cm = state.total_snow_depth_cm
    if snow_model is not None:
        snow_model.validate_strategy(parameters)
        estimate = estimate_snow(
            state,
            None if isnan(normal) else normal,
            vehicle.ground_clearance_mm,
            snow_model,
            constant_n=parameters.snow_resistance_n,
            impending_forward=impending_forward,
        )
        extra = estimate.total_additional_snow_resistance_n if moving else 0.0
        additional = estimate.normalized_snow_resistance if moving else 0.0
        if snow_model.mode == "constant":
            climb_force = parameters.snow_resistance_n
        else:
            climb_force = 0.0
            coeff = estimate.normalized_snow_resistance
            if impending_forward and snow_model.start_factor != 1:
                coeff = estimate_snow(
                    state, None, vehicle.ground_clearance_mm, snow_model
                ).normalized_snow_resistance
            climb_crr = None if climb_crr is None or isnan(coeff) else climb_crr + coeff
        snow_fields = asdict(estimate)
        for key in ("parameter_source", "calibration_status", "uncertainty_reason"):
            snow_fields["snow_" + key] = snow_fields.pop(key)
        for key in ("ground_clearance_mm", "snow_clearance_ratio"):
            del snow_fields[key]
        if not moving:
            for key in (
                "snow_displacement_resistance_n",
                "undercarriage_resistance_n",
                "total_additional_snow_resistance_n",
                "normalized_snow_resistance",
                "lower_scenario_bound_n",
                "upper_scenario_bound_n",
            ):
                snow_fields[key] = 0.0
    eta = _known(parameters.traction_utilization)
    drive = _known(friction.mu_traction)
    brake = _known(friction.mu_braking)
    lateral = _known(friction.mu_lateral)
    side = lateral_acceleration(v, curvature_per_m)
    balance = operating_balance(
        grade, roll, additional, eta, drive, brake, lateral, normal_per_kg, side, requested
    )
    resistance, available, margin, decel, fx, fy, x_limit, ux, uy, combined = balance
    required = max(resistance, 0.0)
    required_braking = max(-resistance, 0.0)
    limit_speed = sqrt(lateral * normal_per_kg / abs(curvature_per_m)) if curvature_per_m else inf
    return dict(
        weight_n=mass * G,
        normal_force_n=normal,
        normal_force_per_kg=normal_per_kg,
        grade_resistance_n=grade * normal,
        rolling_resistance_n=roll * normal,
        snow_resistance_n=extra,
        total_resistance_n=resistance * normal,
        maximum_traction_force_n=drive * normal,
        available_traction_force_n=available * normal,
        available_traction_lower_n=_known(friction.traction.lower_bound) * eta * normal,
        available_traction_upper_n=_known(friction.traction.upper_bound) * eta * normal,
        net_traction_margin_n=margin * normal,
        normalized_traction_margin=margin,
        maximum_longitudinal_acceleration_mps2=margin * normal_per_kg,
        required_traction_force_n=required * normal,
        required_traction_mu=utilization(required, eta),
        theoretical_grade_pct=maximum_grade_pct(
            friction.mu_traction,
            parameters.traction_utilization,
            climb_crr,
            snow_resistance_n=climb_force,
            mass_kg=vehicle.vehicle_mass_kg,
        ),
        maximum_braking_force_n=brake * normal,
        braking_deceleration_mps2=decel,
        downhill_braking_margin=_balance(brake - required_braking),
        required_braking_mu_for_constant_speed=required_braking,
        lateral_acceleration_required_mps2=side,
        lateral_acceleration_available_mps2=lateral * normal_per_kg,
        lateral_force_required_n=side * mass,
        lateral_force_available_n=lateral * normal,
        lateral_force_margin_n=(lateral - fy) * normal,
        lateral_utilization_ratio=uy,
        theoretical_lateral_speed_mps=limit_speed,
        longitudinal_force_required_n=fx * normal,
        normalized_longitudinal_demand=fx,
        operating_traction_margin=_balance(available - fx),
        longitudinal_utilization=ux,
        lateral_utilization=uy,
        combined_utilization=combined,
        combined_margin=_balance(1 - combined),
        remaining_longitudinal_capacity_n=remaining_capacity(x_limit, uy, fx) * normal,
        remaining_lateral_capacity_n=remaining_capacity(lateral, ux, fy) * normal,
        **braking_stop(v, None if isnan(decel) else decel),
        **snow_fields,
        **clearance(snow_depth_cm, vehicle.ground_clearance_mm),
    )


def hill_start(
    vehicle,
    friction,
    parameters,
    profile,
    distance_m,
    window_m=10.0,
    *,
    snow_model=None,
    state=None,
):
    grade = forward_grade(profile, distance_m, window_m)
    result = dict(
        hill_start_grade_pct=grade,
        hill_start_required_force_n=nan,
        hill_start_available_force_n=nan,
        hill_start_margin_n=nan,
        hill_start_margin_normalized=nan,
        hill_start_required_mu=nan,
    )
    if not isnan(grade):
        local = dynamics(
            vehicle,
            friction,
            parameters,
            grade,
            0,
            0,
            impending_forward=True,
            snow_model=snow_model,
            state=state,
        )
        if snow_model is not None:
            result["hill_start_snow_resistance_n"] = local["snow_resistance_n"]
        result.update(
            hill_start_required_force_n=local["required_traction_force_n"],
            hill_start_available_force_n=local["available_traction_force_n"],
            hill_start_margin_n=local["net_traction_margin_n"],
            hill_start_margin_normalized=local["normalized_traction_margin"],
            hill_start_required_mu=local["required_traction_mu"],
        )
    return result
