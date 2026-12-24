import numpy as np

G = 9.80665
M_PER_MILE = 1609.344


def _finite(value):
    x = np.asarray(value)
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected finite numeric inputs")
    return x.astype(float, copy=False)


def _speed(value):
    v = _finite(value)
    if np.any(v < 0):
        raise ValueError("Negative speed")
    return v


def kmh_to_mps(speed):
    return _speed(speed) / 3.6


def mps_to_kmh(speed):
    return _speed(speed) * 3.6


def mph_to_mps(speed):
    return _speed(speed) * (M_PER_MILE / 3600)


def mps_to_mph(speed):
    return _speed(speed) / (M_PER_MILE / 3600)


def grade_to_angle(grade_pct):
    return np.arctan(_finite(grade_pct) / 100)


def angle_to_grade(angle_rad):
    theta = _finite(angle_rad)
    if np.any(abs(theta) >= np.pi / 2):
        raise ValueError("Inclination must be strictly between -π/2 and π/2")
    return 100 * np.tan(theta)


def calculate_weight(mass_kg):
    m = _finite(mass_kg)
    if np.any(m <= 0):
        raise ValueError("Mass must be positive")
    return m * G


def calculate_normal_force(mass_kg, grade_pct):
    return calculate_weight(mass_kg) * np.cos(grade_to_angle(grade_pct))


def calculate_grade_resistance(mass_kg, grade_pct):
    return calculate_weight(mass_kg) * np.sin(grade_to_angle(grade_pct))


def calculate_gravitational_acceleration_along_road(grade_pct):
    return -G * np.sin(grade_to_angle(grade_pct))
