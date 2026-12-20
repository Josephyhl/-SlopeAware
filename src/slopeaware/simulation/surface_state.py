"""Synthetic controls for the single-layer surface model."""

from dataclasses import dataclass, replace

from slopeaware.roads.attributes import RoadAttributes, RoadInterval, SurfaceProfile
from slopeaware.roads.maintenance import MaintenanceObservation
from slopeaware.surface.maintenance import MaintenanceEvent, observed_events
from slopeaware.surface.simulation import simulate, simulate_route
from slopeaware.surface.state import SurfaceParameters, SurfaceState
from slopeaware.weather.profile import WeatherProfile

from .geometry import generate_geometry
from .roads import generate_road
from .weather import controlled_experiments, generate_weather


@dataclass(frozen=True)
class Experiment:
    weather: WeatherProfile
    initial: SurfaceState
    events: tuple[MaintenanceEvent, ...] = ()
    assumption: str = "No maintenance during the experiment"

    def run(self):
        return simulate(self.weather, self.weather.timestamp[-1], self.initial, events=self.events)


def surface_experiments(timestep_minutes=5):
    weather, reports = controlled_experiments()
    cold = weather["A"]
    start, end = cold.timestamp[[0, -1]]
    base = SurfaceParameters(
        timestep_minutes=timestep_minutes,
        solar_absorptivity=0,
        drainage_per_hour=0,
        hourly_compaction_fraction=0,
    )
    dry = SurfaceState.dry(start, -5, base)
    snow = replace(dry, fresh_snow_swe_mm=12)
    hour = generate_weather(
        duration_hours=1,
        temperature_pattern="constant",
        baseline_temperature_c=0,
        temperature_noise_scale=0,
    )

    def closed(flux, ice, water):
        params = replace(base, extra_flux_w_m2=flux, air_exchange_w_m2_k=0)
        return Experiment(hour, SurfaceState(start, 0, 0, 0, water, ice, parameters=params))

    cases = {
        "A": Experiment(cold, dry),
        "B": Experiment(weather["B"], dry),
        "C": Experiment(
            hour,
            replace(
                snow, parameters=replace(base, hourly_compaction_fraction=1, air_exchange_w_m2_k=0)
            ),
        ),
        "D": Experiment(
            hour, snow, (MaintenanceEvent(hour.timestamp[-1], "plowing"),), "Plow at hour 1"
        ),
        "E": closed(334000 / 3600, 5, 0),
        "F": closed(-668000 / 3600, 0, 5),
    }
    for key, rate in [("G_high", 1.5), ("G_low", 0.05)]:
        params = replace(base, drainage_per_hour=rate)
        cases[key] = Experiment(weather["D"], SurfaceState.dry(start, 3, params))
    for key, source in [("H1", "G1"), ("H2", "G2")]:
        w = weather[source]
        events = observed_events(w, end, (reports[source],))
        cases[key] = Experiment(w, dry, tuple(events), "Timed Phase 5A plowing report")
    cases["I_none"] = Experiment(weather["H"], dry, (), "Unknown timing, assume no plow")
    cases["I_late"] = Experiment(
        weather["H"], dry, cases["H1"].events, "Unknown timing, assume a plow at hour 47"
    )
    cases["K"] = Experiment(weather["I"], dry)
    return cases


def spatial_experiment(timestep_minutes=5):
    weather = controlled_experiments()[0]["B"]
    end = weather.timestamp[-1]

    def section(a, b, material, hours):
        obs = MaintenanceObservation(
            is_plowed=hours is not None,
            hours_since_plowing=hours,
            observation_time=end,
            observation_source="synthetic",
        )
        attrs = (
            RoadAttributes("driveway", is_private=True) if material == "dirt" else RoadAttributes()
        )
        return RoadInterval(a, b, material, attrs, observation=obs)

    road = SurfaceProfile(
        1000,
        (
            section(0, 700, "asphalt", 1),
            section(700, 900, "gravel", 4),
            section(900, 1000, "dirt", None),
        ),
        (700, 950),
    )
    profile = generate_road("custom", segments=[(400, 0), (400, 12), (200, -10)])
    geometry = generate_geometry("sharp_curve", road_length_m=1000)
    params = SurfaceParameters(
        timestep_minutes=timestep_minutes,
        solar_absorptivity=0,
        hourly_compaction_fraction=0,
        drainage_per_hour=0,
    )
    initial = {
        s.start_distance_m: SurfaceState.dry(weather.timestamp[0], -5, params)
        for s in road.intervals
    }
    histories = simulate_route(road, weather, end, initial)
    return road, profile, geometry, weather, histories
