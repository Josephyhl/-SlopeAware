from math import inf, isnan, nan, sqrt

from slopeaware.friction.model import FrictionEstimate
from slopeaware.roads.features import forward_grade

from .braking import braking_stop
from .configuration import Assumptions, VehicleConfiguration, number
from .cornering import combined_utilization, lateral_acceleration, remaining_capacity, utilization
from .forces import G, calculate_normal_force
from .resistance import clearance, rolling_resistance
from .traction import maximum_grade_pct


def _known(x):
    return nan if x is None else float(x)


def _balance(x):
    return 0.0 if abs(x) < 1e-12 else x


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
    resistance = grade + roll + (extra / normal if extra else 0.0)
    eta = _known(parameters.traction_utilization)
    drive = _known(friction.mu_traction)
    available = drive * eta
    brake = _known(friction.mu_braking)
    lateral = _known(friction.mu_lateral)
    margin = _balance(available - resistance)
    required = max(resistance, 0.0)
    required_braking = max(-resistance, 0.0)
    decel = normal_per_kg * _balance(brake + resistance)
    side = lateral_acceleration(v, curvature_per_m)
    fx = _balance(requested / normal_per_kg + resistance)
    fy = side / normal_per_kg
    x_limit = brake if fx < 0 else available
    ux, uy = utilization(fx, x_limit), utilization(fy, lateral)
    combined = combined_utilization(ux, uy)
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
            parameters.crr,
            snow_resistance_n=parameters.snow_resistance_n,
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
        longitudinal_utilization=ux,
        lateral_utilization=uy,
        combined_utilization=combined,
        combined_margin=_balance(1 - combined),
        remaining_longitudinal_capacity_n=remaining_capacity(x_limit, uy, fx) * normal,
        remaining_lateral_capacity_n=remaining_capacity(lateral, ux, fy) * normal,
        **braking_stop(v, None if isnan(decel) else decel),
        **clearance(snow_depth_cm, vehicle.ground_clearance_mm),
    )


def hill_start(vehicle, friction, parameters, profile, distance_m, window_m=10.0):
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
        local = dynamics(vehicle, friction, parameters, grade, 0, 0, impending_forward=True)
        result.update(
            hill_start_required_force_n=local["required_traction_force_n"],
            hill_start_available_force_n=local["available_traction_force_n"],
            hill_start_margin_n=local["net_traction_margin_n"],
            hill_start_margin_normalized=local["normalized_traction_margin"],
            hill_start_required_mu=local["required_traction_mu"],
        )
    return result
