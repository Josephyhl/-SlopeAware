from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Literal

import numpy as np

from slopeaware.roads.attributes import SurfaceProfile
from slopeaware.roads.surface import SurfaceMaterial
from slopeaware.surface.classification import classify
from slopeaware.surface.simulation import simulate_route
from slopeaware.surface.state import SurfaceState
from slopeaware.weather.profile import WeatherProfile, utc

from .parameters import DIRECTIONS, REGISTRY, Band, Parameter
from .tires import TireConfiguration

Mode = Literal["evidence_only", "synthetic"]


def friction_force(mu: float, normal_force_n: float) -> float:
    if not all(isfinite(x) and x >= 0 for x in (mu, normal_force_n)):
        raise ValueError("Expected finite nonnegative coefficient and normal force")
    return mu * normal_force_n


@dataclass(frozen=True)
class FrictionEstimate:
    traction: Band = Band()
    braking: Band = Band()
    lateral: Band = Band()
    parameter_source: str = "unknown"
    calibration_status: str = "unknown"
    uncertainty_reason: str = "unsupported"
    source_reference: str = ""

    def __post_init__(self):
        if not all(isinstance(getattr(self, d), Band) for d in DIRECTIONS):
            raise ValueError("Expected a Band for each direction")
        if self.calibration_status not in ("synthetic", "calibrated", "unknown"):
            raise ValueError("Invalid calibration status")

    @property
    def mu_traction(self):
        return self.traction.central

    @property
    def mu_braking(self):
        return self.braking.central

    @property
    def mu_lateral(self):
        return self.lateral.central

    def as_record(self):
        row = dict(
            parameter_source=self.parameter_source,
            calibration_status=self.calibration_status,
            source_reference=self.source_reference,
            uncertainty_reason=self.uncertainty_reason,
        )
        for d in DIRECTIONS:
            band = getattr(self, d)
            row[f"mu_{d}"] = band.central
            row[f"mu_{d}_lower_bound"] = band.lower_bound
            row[f"mu_{d}_upper_bound"] = band.upper_bound
        return row


def estimate_friction(
    tire: TireConfiguration,
    material: SurfaceMaterial | str,
    state: SurfaceState,
    *,
    mode: Mode = "evidence_only",
    registry: Sequence[Parameter] = REGISTRY,
    speed_mps: float | None = None,
    maintenance_unknown: bool = False,
) -> FrictionEstimate:
    """Select exact matches only. Mixed stores can supply a synthetic envelope without a center."""
    if mode not in ("synthetic", "evidence_only"):
        raise ValueError("Invalid operating mode")
    if speed_mps is not None and (not isfinite(speed_mps) or speed_mps < 0):
        raise ValueError("Invalid speed")
    flags = classify(state)
    condition = flags["condition"]
    material = SurfaceMaterial(material)
    reasons = ["missing maintenance history"] if maintenance_unknown else []
    missing = [
        label
        for value, label in [
            (tire.tire_type, "tire category"),
            (tire.traction_device, "device"),
            (material, "material"),
            (condition, "surface state"),
        ]
        if value == "unknown"
    ]
    if missing:
        return FrictionEstimate(
            uncertainty_reason=", ".join(reasons + ["unknown " + s for s in missing])
        )
    if condition == "mixed" and mode == "synthetic":
        conditions = [
            name
            for name, flag in [
                ("wet", "has_liquid_water"),
                ("ice", "has_ice"),
                ("fresh_snow", "has_fresh_snow"),
                ("packed_snow", "has_packed_snow"),
            ]
            if flags[flag]
        ]
        reasons.append("mixed surface, unknown contact distribution")
    else:
        conditions = [condition]
    return _lookup(tire, material, state, mode, registry, speed_mps, conditions, reasons)


def _lookup(tire, material, state, mode, registry, speed_mps, conditions, reasons):
    status = "synthetic" if mode == "synthetic" else "calibrated"
    candidates = [
        p
        for p in registry
        if p.calibration_status == status
        and p.material == material
        and p.tire_type == tire.tire_type
        and p.device == tire.traction_device
        and p.condition in conditions
    ]
    used = []
    bands = {}
    for direction in DIRECTIONS:
        components = []
        for name in conditions:
            matches = [p for p in candidates if p.direction == direction and p.condition == name]
            eligible = [
                p
                for p in matches
                if all(
                    domain is None or (x is not None and domain[0] <= x <= domain[1])
                    for x, domain in [
                        (state.surface_temperature_c, p.temperature_range_c),
                        (speed_mps, p.speed_range_mps),
                    ]
                )
            ]
            if not eligible:
                cause = (
                    "missing or out-of-domain temperature/speed"
                    if matches
                    else (
                        "unsupported device combination"
                        if tire.traction_device != "none"
                        else "unsupported combination"
                    )
                )
                reasons.append(f"{direction} {name}: {cause}")
                break
            if len(eligible) > 1:
                raise ValueError("Overlapping friction parameter domains")
            p = eligible[0]
            factor = 1.0
            if p.temperature_curve:
                knots, values = zip(*p.temperature_curve)
                factor = float(np.interp(state.surface_temperature_c, knots, values))
            b = p.band
            components.append(
                Band(b.central * factor, b.lower_bound * factor, b.upper_bound * factor)
            )
            used.append(p)
        else:
            bands[direction] = (
                components[0]
                if len(components) == 1
                else Band(
                    None,
                    min(b.lower_bound for b in components),
                    max(b.upper_bound for b in components),
                )
            )
    if not bands:
        return FrictionEstimate(uncertainty_reason=", ".join(reasons))
    reasons.append("tire category variability")
    if mode == "synthetic":
        reasons.append("synthetic assumptions")
    return FrictionEstimate(
        **bands,
        parameter_source=", ".join(sorted({p.parameter_source for p in used})),
        calibration_status=status,
        uncertainty_reason=", ".join(reasons),
        source_reference=", ".join(sorted({p.source_reference for p in used})),
    )


@dataclass(frozen=True)
class FrictionInterval:
    road_id: str
    start_distance_m: float
    end_distance_m: float
    tire: TireConfiguration
    surface_material: SurfaceMaterial
    state: SurfaceState
    estimate: FrictionEstimate

    def __post_init__(self):
        if not self.road_id or not 0 <= self.start_distance_m < self.end_distance_m < np.inf:
            raise ValueError("Invalid route interval")
        object.__setattr__(self, "surface_material", SurfaceMaterial(self.surface_material))

    def as_record(self):
        s = self.state
        return dict(
            road_id=self.road_id,
            start_distance_m=self.start_distance_m,
            end_distance_m=self.end_distance_m,
            tire_type=self.tire.tire_type,
            traction_device=self.tire.traction_device,
            surface_material=self.surface_material.value,
            analysis_time=s.timestamp,
            surface_temperature_c=s.surface_temperature_c,
            fresh_snow_depth_cm=s.fresh_snow_depth_cm,
            packed_snow_depth_cm=s.packed_snow_depth_cm,
            ice_thickness_mm=s.ice_thickness_mm,
            liquid_water_mm=s.liquid_water_mm,
            liquid_water_fraction=s.liquid_water_fraction,
            **classify(s),
            **self.estimate.as_record(),
        )


def friction_profile(
    road_id: str,
    surface: SurfaceProfile,
    states: Mapping[float, SurfaceState],
    tire: TireConfiguration,
    analysis_time: datetime,
    *,
    mode: Mode = "evidence_only",
    registry: Sequence[Parameter] = REGISTRY,
    speed_mps: float | None = None,
):
    """Use synchronized snapshots reconstructed as of the cutoff, keyed by section start."""
    cutoff = utc(analysis_time)
    rows = []
    if any(not 0 <= x < surface.road_length_m for x in states):
        raise ValueError("State boundary outside route")
    starts = np.array([s.start_distance_m for s in surface.intervals])
    edges = np.union1d(starts, [*states, surface.road_length_m])
    for a, b in zip(edges[:-1], edges[1:]):
        section = surface.intervals[starts.searchsorted(a, "right") - 1]
        state = states[a] if a in states else SurfaceState.unknown(cutoff)
        if state.timestamp != cutoff:
            raise ValueError("Snapshot must match analysis time")
        obs = section.observation
        unknown = (
            obs.observation_time is None
            or utc(obs.observation_time) > cutoff
            or (obs.is_plowed is None or (obs.is_plowed and obs.hours_since_plowing is None))
        )
        estimate = estimate_friction(
            tire,
            section.surface_material,
            state,
            mode=mode,
            registry=registry,
            speed_mps=speed_mps,
            maintenance_unknown=unknown,
        )
        rows.append(
            FrictionInterval(road_id, a, b, tire, section.surface_material, state, estimate)
        )
    return rows


def simulate_friction(
    road_id: str,
    surface: SurfaceProfile,
    weather: WeatherProfile,
    analysis_time: datetime,
    initial_states: Mapping[float, SurfaceState],
    tire: TireConfiguration,
    *,
    mode: Mode = "evidence_only",
    registry: Sequence[Parameter] = REGISTRY,
    speed_mps: float | None = None,
    events=None,
    materials=None,
):
    histories = simulate_route(
        surface, weather, analysis_time, initial_states, events=events, materials=materials
    )
    return friction_profile(
        road_id,
        surface,
        {a: h[-1].state for a, h in histories.items()},
        tire,
        analysis_time,
        mode=mode,
        registry=registry,
        speed_mps=speed_mps,
    )
