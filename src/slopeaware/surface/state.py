from dataclasses import dataclass, fields
from datetime import datetime
from math import isfinite

from slopeaware.weather.profile import utc

LATENT_HEAT_J_KG = 334_000.0


@dataclass(frozen=True)
class SurfaceParameters:
    heat_capacity_j_m2_k: float = 120000
    relaxation_hours: float = 2
    air_exchange_w_m2_k: float | None = None
    wind_exchange_w_s_m3_k: float = 0
    solar_absorptivity: float = 0.55
    freezing_point_c: float = 0
    extra_flux_w_m2: float = 0
    fresh_density_kg_m3: float = 100
    packed_density_kg_m3: float = 300
    ice_density_kg_m3: float = 917
    hourly_compaction_fraction: float = 0.02
    drainage_per_hour: float = 0.5
    infiltration_per_hour: float = 0
    frozen_infiltration_fraction: float = 0
    retention_mm: float = 0.5
    fresh_plow_fraction: float = 0.8
    packed_plow_fraction: float = 0.2
    salt_dose_g_m2: float = 10
    salt_washoff_fraction: float = 0
    threshold_mm: float = 0.01
    timestep_minutes: float = 5

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "air_exchange_w_m2_k" and value is None:
                continue
            if isinstance(value, bool) or not isfinite(value):
                raise ValueError(f.name)
            if f.name not in ("freezing_point_c", "extra_flux_w_m2") and value < 0:
                raise ValueError(f.name)
            if (f.name.endswith("_fraction") or f.name == "solar_absorptivity") and value > 1:
                raise ValueError(f.name)
        if (
            min(
                self.heat_capacity_j_m2_k,
                self.relaxation_hours,
                self.fresh_density_kg_m3,
                self.packed_density_kg_m3,
                self.ice_density_kg_m3,
                self.threshold_mm,
                self.timestep_minutes,
            )
            <= 0
        ):
            raise ValueError("Capacities, times, densities and threshold must be positive")
        if self.fresh_density_kg_m3 > self.packed_density_kg_m3:
            raise ValueError("Packed snow cannot be less dense than fresh snow")

    @property
    def air_exchange(self):
        if self.air_exchange_w_m2_k is not None:
            return self.air_exchange_w_m2_k
        return self.heat_capacity_j_m2_k / (3600 * self.relaxation_hours)


@dataclass(frozen=True)
class SurfaceState:
    timestamp: datetime
    surface_temperature_c: float | None
    fresh_snow_swe_mm: float | None
    packed_snow_swe_mm: float | None
    liquid_water_mm: float | None
    ice_swe_mm: float | None
    surface_salt_mass_g_m2: float | None = 0
    cumulative_runoff_mm: float | None = 0
    cumulative_infiltration_mm: float | None = 0
    cumulative_evaporation_mm: float | None = 0
    cumulative_plowed_swe_mm: float | None = 0
    cumulative_salt_applied_g_m2: float | None = 0
    cumulative_salt_removed_g_m2: float | None = 0
    parameters: SurfaceParameters = SurfaceParameters()

    def __post_init__(self):
        object.__setattr__(self, "timestamp", utc(self.timestamp))
        for f in fields(self):
            if f.name in ("timestamp", "parameters"):
                continue
            value = getattr(self, f.name)
            if value is None and (
                not f.name.startswith("cumulative") or self.liquid_water_mm is None
            ):
                continue
            if (
                value is None
                or isinstance(value, bool)
                or not isfinite(value)
                or (f.name != "surface_temperature_c" and value < 0)
            ):
                raise ValueError(f.name)

    @classmethod
    def dry(cls, timestamp, temperature_c, parameters=SurfaceParameters()):
        return cls(timestamp, temperature_c, 0, 0, 0, 0, parameters=parameters)

    @classmethod
    def unknown(cls, timestamp, parameters=SurfaceParameters()):
        return cls(
            timestamp,
            None,
            None,
            None,
            None,
            None,
            None,
            parameters=parameters,
            cumulative_runoff_mm=None,
            cumulative_infiltration_mm=None,
            cumulative_evaporation_mm=None,
            cumulative_plowed_swe_mm=None,
            cumulative_salt_applied_g_m2=None,
            cumulative_salt_removed_g_m2=None,
        )

    @property
    def fresh_snow_depth_cm(self):
        if self.fresh_snow_swe_mm is not None:
            return 100 * self.fresh_snow_swe_mm / self.parameters.fresh_density_kg_m3

    @property
    def packed_snow_depth_cm(self):
        if self.packed_snow_swe_mm is not None:
            return 100 * self.packed_snow_swe_mm / self.parameters.packed_density_kg_m3

    @property
    def total_snow_depth_cm(self):
        if self.fresh_snow_depth_cm is not None and self.packed_snow_depth_cm is not None:
            return self.fresh_snow_depth_cm + self.packed_snow_depth_cm

    @property
    def ice_thickness_mm(self):
        if self.ice_swe_mm is not None:
            return 1000 * self.ice_swe_mm / self.parameters.ice_density_kg_m3

    @property
    def total_surface_water_equivalent_mm(self):
        stores = (
            self.fresh_snow_swe_mm,
            self.packed_snow_swe_mm,
            self.liquid_water_mm,
            self.ice_swe_mm,
        )
        if None not in stores:
            return sum(stores)

    @property
    def liquid_water_fraction(self):
        total = self.total_surface_water_equivalent_mm
        if total is not None:
            return self.liquid_water_mm / total if total else 0.0

    @property
    def accounted_water_mm(self):
        if self.total_surface_water_equivalent_mm is not None:
            return (
                self.total_surface_water_equivalent_mm
                + self.cumulative_runoff_mm
                + self.cumulative_infiltration_mm
                + self.cumulative_evaporation_mm
                + self.cumulative_plowed_swe_mm
            )
