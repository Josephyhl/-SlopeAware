"""Independent matched road controls using the Phase 7A.1 simulator settings."""

from pathlib import Path

import numpy as np
import pandas as pd

from slopeaware.dataset.checkpoint import atomic, read
from slopeaware.dataset.features import extract, pilot_inputs
from slopeaware.friction.model import friction_profile
from slopeaware.friction.tires import TireConfiguration
from slopeaware.risk.monte_carlo import Settings, simulate
from slopeaware.roads.attributes import RoadAttributes, RoadInterval, SurfaceProfile
from slopeaware.roads.maintenance import MaintenanceObservation, MaintenancePolicy
from slopeaware.simulation.geometry import generate_geometry, geometry_experiments
from slopeaware.simulation.roads import generate_road
from slopeaware.simulation.weather import PrecipitationEvent, generate_weather
from slopeaware.surface.simulation import simulate_route
from slopeaware.surface.state import SurfaceParameters, SurfaceState
from slopeaware.terrain.geometry import RoadGeometry
from slopeaware.vehicle.configuration import Assumptions, VehicleConfiguration
from slopeaware.vehicle.forces import kmh_to_mps
from slopeaware.vehicle.parameters import SYNTHETIC_UTILIZATION
from slopeaware.vehicle.snow_resistance import SnowModel

from .artifacts import trusted_path
from .dataset import GROUPS, validate_inputs
from .inference import load_model

FACTORS = ("climb", "bend", "unplowed", "ice", "stop")


def geometry(factor, aligned):
    if factor != "bend":
        return geometry_experiments()["E" if factor == "climb" and not aligned else "D"]
    arc = generate_geometry(
        "sharp_curve", road_length_m=100, sampling_interval_m=1, turn_radius_m=30
    )
    extra = np.arange(1.0, 101.0)
    if aligned:
        g = RoadGeometry(
            np.r_[arc.distance_m, 100 + extra],
            np.r_[arc.x_m, np.repeat(arc.x_m[-1], 100)],
            np.r_[arc.y_m, arc.y_m[-1] + extra],
        )
    else:
        g = RoadGeometry(
            np.r_[extra - 1, 100 + arc.distance_m],
            np.r_[extra - 1, 100 + arc.x_m],
            np.r_[np.zeros(100), arc.y_m],
        )
    return g, generate_road(
        "custom", road_length_m=200, sampling_interval_m=200, segments=[(35, 0), (30, 15), (135, 0)]
    )


def conditions(factor, aligned, road=None, stops=None):
    g, p = road or geometry(factor, aligned)
    start = 85 if aligned else 20
    if stops is None:
        stops = ((90 if aligned else 25),) if factor == "stop" else ()
    edges = [0, 20, 50, 85, 115, 200]
    ice = factor == "ice"
    settings = dict(
        baseline_temperature_c=-7,
        daily_temperature_amplitude_c=1,
        peak_solar_w_m2=30,
        random_seed=8172,
    )
    snow = generate_weather(
        "heavy_snowfall", events=(PrecipitationEvent(40, 6, 3, "snow"),), **settings
    )
    clear = generate_weather("clear_cold", events=(), **settings)
    rain = generate_weather(
        "freezing_rain", events=(PrecipitationEvent(40, 3, 1, "freezing_rain"),), **settings
    )
    weather = clear if ice else snow
    end = weather.timestamp[-1]
    params = SurfaceParameters(hourly_compaction_fraction=0, timestep_minutes=10)
    parts = []
    states = {}
    for a, b in zip(edges, edges[1:]):
        plowed = factor == "unplowed" and a != start
        obs = MaintenanceObservation(
            plowed,
            False,
            False,
            1 if plowed else None,
            observation_time=end,
            observation_source="synthetic",
        )
        parts.append(
            RoadInterval(
                a,
                b,
                "asphalt",
                RoadAttributes("residential", 6, 2, False),
                MaintenancePolicy(True, "municipal", "regular"),
                obs,
            )
        )
    surface = SurfaceProfile(200, tuple(parts), stops)
    for history in [clear, rain] if ice else [snow]:
        initial = {
            a: SurfaceState.dry(history.timestamp[0], history.air_temperature_c[0], params)
            for a in edges[:-1]
        }
        simulated = simulate_route(surface, history, end, initial)
        for a, h in simulated.items():
            if not ice or (a == start) == (history is rain):
                states[a] = h[-1].state
    if ice and not all((s.ice_swe_mm > 0) == (a == start) for a, s in states.items()):
        raise ValueError("Icy patch reconstruction failed")
    return (g, p, stops), weather, surface, states


def evaluate_case(data, inputs, speed, tire, seed):
    road, weather, surface, states = inputs
    g, p, _ = road
    end = weather.timestamp[-1]
    row = dict(
        vehicle_type="sedan",
        drivetrain="fwd",
        transmission="automatic",
        tire_type=tire,
        traction_device="none",
        speed_kmh=speed,
    )
    features = extract(row, road, surface, weather, end, states)
    v = VehicleConfiguration(
        "sedan", "fwd", TireConfiguration(tire), "automatic", *data["presets"]["sedan"]
    )
    velocity = kmh_to_mps(speed)
    sections = friction_profile(
        "paired", surface, states, v.tire, end, mode="synthetic", speed_mps=velocity
    )
    result = simulate(
        v,
        sections,
        surface,
        p,
        g,
        end,
        velocity,
        mode="synthetic",
        parameters=Assumptions(SYNTHETIC_UTILIZATION["fwd"], 0.012, rolling_basis="background"),
        snow_model=SnowModel(data["resistance"], k_underbody=0.1),
        **data["contact"],
        config=Settings(data["samples"], seed, data["mc_batch_size"], data["uncertainty"]),
    )
    if result.route["route_coverage_ratio"] < 0.9:
        raise ValueError("Incomplete controlled pair")
    return features, result.route["route_exceedance_rate"]


def cases():
    for i, factor in enumerate(FACTORS):
        yield factor, 710000 + i * 1000, dict(factor=factor)


def controls(cfg, designs=None):
    data = read(Path(cfg["dataset"]) / "config.json")
    folder = Path(cfg["results"]) / "controls"
    designs = list(designs or cases())
    frames = []
    for i, (name, base, spec) in enumerate(designs):
        path = folder / (name + ".csv")
        if not path.exists():
            rows = []
            for side in (True, False):
                inputs = conditions(aligned=side, **spec)
                for t, tire in enumerate(("all_season", "winter")):
                    for speed in range(15, 41, 5):
                        seed = base + 100 * t + speed
                        x, y = evaluate_case(data, inputs, speed, tire, seed)
                        rows.append(dict(pair=seed, factor=name, aligned=side, actual=y, **x))
            atomic(path, pd.DataFrame(rows))
        frames.append(pd.read_csv(path))
        print(f"Spatial controls {i + 1}/{len(designs)}", flush=True)
    return pd.concat(frames, ignore_index=True)


def differences(actual, predicted):
    return dict(
        target_difference=actual,
        predicted_difference=predicted,
        difference_ae=abs(predicted - actual),
        ordered=np.where(actual != 0, np.sign(actual) == np.sign(predicted), np.nan),
        predicted_tie=predicted == 0,
    )


def run(cfg):
    out = Path(cfg["results"])
    rows = controls(cfg)
    x = validate_inputs(pilot_inputs(rows.drop(columns=["pair", "factor", "aligned", "actual"])))
    aggregate = x[[k for k in x if GROUPS[k] != "interaction"]].set_axis(rows.pair)
    left = aggregate[rows.aligned.to_numpy()]
    right = aggregate[~rows.aligned.to_numpy()].loc[left.index]
    pd.testing.assert_frame_equal(left, right, check_exact=False, atol=1e-9, rtol=1e-9)
    predictions = []
    # Ablation reuses one fit for identical feature sets, so resolve the stored artifact name.
    stored = pd.read_csv(out / "leave_one_group_out.csv").set_index("variant").artifact
    for name in (cfg["primary"] + "_opt", "minus_interaction", *cfg["references"]):
        predictor = load_model(trusted_path(cfg, stored.get(name, name)))
        rows["prediction"] = predictor.predict_batch(x).prediction_clipped
        a = rows[rows.aligned].set_index("pair")
        b = rows[~rows.aligned].set_index("pair").loc[a.index]
        frame = a[["factor", "speed_kmh", "tire_type"]].assign(
            model=name,
            actual_aligned=a.actual,
            actual_separate=b.actual,
            pred_aligned=a.prediction,
            pred_separate=b.prediction,
            **differences(a.actual - b.actual, a.prediction - b.prediction),
        )
        predictions.append(frame.reset_index())
    table = pd.concat(predictions)
    atomic(out / "spatial_pair_evaluation.csv", table)
    for key in ("factor", "speed_kmh"):
        summary = table.groupby(["model", key]).agg(
            n=("pair", "size"),
            non_ties=("ordered", "count"),
            ordering=("ordered", "mean"),
            difference_mae=("difference_ae", "mean"),
        )
        atomic(out / f"spatial_by_{key}.csv", summary.reset_index())
