from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.friction.model import FrictionEstimate
from slopeaware.simulation.vehicle import (
    BASE,
    CONTROLS,
    ELLIPSE_POINTS,
    SPEEDS,
    UTILIZATIONS,
    VEHICLES,
    fixed_friction,
    stop_controls,
    terrain_controls,
    winter_road,
    winter_run,
)
from slopeaware.vehicle.configuration import Assumptions
from slopeaware.vehicle.cornering import combined_utilization, lateral_acceleration
from slopeaware.vehicle.dynamics import dynamics
from slopeaware.vehicle.forces import calculate_grade_resistance, calculate_normal_force, kmh_to_mps
from slopeaware.vehicle.traction import maximum_grade_pct
from slopeaware.vehicle.uncertainty import METRICS, sample_dynamics, statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs"


def metadata(name, road, vehicle, speed, mode="synthetic"):
    return dict(
        scenario_id=name,
        road_id=road,
        vehicle_type=vehicle.vehicle_type,
        drivetrain=vehicle.drivetrain,
        transmission=vehicle.transmission,
        vehicle_mass_kg=vehicle.vehicle_mass_kg,
        ground_clearance_mm=vehicle.ground_clearance_mm,
        tire_type=vehicle.tire.tire_type,
        traction_device=vehicle.tire.traction_device,
        speed_kmh=speed,
        speed_mps=kmh_to_mps(speed),
        mode=mode,
        vehicle_source="synthetic",
    )


def braking_controls():
    params = Assumptions(0.8, 0)
    for grade in sorted(set(range(-40, 21, 2)) | {-29}):
        f = fixed_friction(0.3)
        yield (
            metadata(f"E_{grade}", "constant", BASE, 36)
            | asdict(params)
            | f.as_record()
            | dict(grade_pct=grade)
            | dynamics(BASE, f, params, grade, 0, 10)
        )
    unknown = FrictionEstimate()
    yield (
        metadata("E_unknown", "constant", BASE, 36, "evidence_only")
        | asdict(params)
        | unknown.as_record()
        | dict(grade_pct=0)
        | dynamics(BASE, unknown, params, 0, 0, 10)
    )


def uncertainty(intervals, rows):
    sites, records = [], []
    for x, interval in zip((500, 750, 950), intervals, strict=True):
        row = next(r for r in rows if r["start_distance_m"] <= x < r["end_distance_m"])
        params = Assumptions(row["traction_utilization"], row["crr"], source=row["source"])
        sites.append((interval.estimate, params, row["grade_pct"], row["curvature_per_m"]))
        records.append(
            metadata(f"I_mc_{x}", "J", BASE, 30) | interval.as_record() | dict(distance_m=x)
        )
    estimate, params, _, _ = sites[0]
    for mode, f in (("synthetic", estimate), ("evidence_only", FrictionEstimate())):
        sites.append((f, params, -30, 0))
        records.append(
            metadata("stress_" + mode, "constant", BASE, 30, mode)
            | f.as_record()
            | dict(surface_material="asphalt", condition="fresh_snow")
        )
    samples = sample_dynamics(BASE, sites, kmh_to_mps(30), samples=2000, seed=42)
    for record, (_, params, grade, k), values in zip(records, sites, samples, strict=True):
        record.update(
            asdict(params),
            grade_pct=grade,
            curvature_per_m=k,
            seed=42,
            distribution="uniform",
            **statistics(values),
        )
    return records, samples


def export():
    profiles, segments, routes, stops = [], [], [], []

    def add(meta, run):
        rows, parts, summary, locations = run
        first = rows[0]
        common = meta | {
            k: first[k]
            for k in (
                "analysis_time",
                "parameter_source",
                "calibration_status",
                "traction_utilization",
                "source",
                "snow_resistance_n",
            )
        }
        profiles.extend(meta | r for r in rows)
        segments.extend(common | r for r in parts)
        routes.append(common | summary)
        stops.extend(meta | r | dict(hill_start_speed_mps=0) for r in locations)

    for stop in stop_controls():
        stops.append(
            metadata("D_" + stop["road_id"], stop["road_id"], BASE, 0)
            | fixed_friction(0.2).as_record()
            | asdict(Assumptions(0.8, 0.02))
            | stop
            | dict(hill_start_speed_mps=0)
        )
    for name, run in terrain_controls():
        add(metadata("H_" + name, name, BASE, 30), run)
    road = winter_road()
    for label, vehicle in (VEHICLES | CONTROLS).items():
        for speed in SPEEDS if label in VEHICLES else (30,):
            intervals, run = winter_run(road, vehicle, speed)
            add(metadata(f"I_{label}_{speed}", "J", vehicle, speed), run)
            if label == "fwd_sedan" and speed == 30:
                records, samples = uncertainty(intervals, run[0])
    for label, params in (
        ("rolling_only", Assumptions(0.6, 0.05)),
        ("background", Assumptions(0.6, 0.012)),
        ("snow_only", Assumptions(0.6, 0.012, 200, "synthetic background plus snow")),
    ):
        _, run = winter_run(road, parameters=params)
        add(metadata("I_" + label, "J", BASE, 30), run)
    _, run = winter_run(road, mode="evidence_only")
    add(metadata("I_evidence", "J", BASE, 30, "evidence_only"), run)
    tables = dict(
        dynamics_profiles=profiles,
        segment_features=segments,
        route_features=routes,
        hill_start=stops,
        braking=list(braking_controls()),
        uncertainty=records,
    )
    frames = {}
    for name, values in tables.items():
        frame = pd.DataFrame(values)
        if "is_plowed" in frame:
            frame["is_plowed"] = frame["is_plowed"].astype("Int8")
        frame.to_csv(DATA / f"vehicle_{name}.csv", index=False)
        frames[name] = frame
    return frames, samples


def chart(title, x, y):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"vehicle_{name}.png", dpi=220)
    plt.close(fig)


def controls(frames):
    grades = np.linspace(-20, 20, 161)
    force = calculate_grade_resistance(1500, grades)
    fig, ax = chart("Synthetic 1,500 kg vehicle · steady travel", "Grade (%)", "Force (kN)")
    ax.plot(grades, force / 1000, label="Signed grade resistance")
    ax.plot(
        grades,
        np.maximum(0, force + 0.02 * calculate_normal_force(1500, grades)) / 1000,
        label="Required propulsion, Crr = 0.02",
    )
    ax.legend()
    save(fig, "grade_forces")

    fig, ax = chart(
        "Synthetic drivetrain scenarios · μ = 0.20, Crr = 0.02",
        "Traction utilization",
        "Theoretical climbing grade (%)",
    )
    ax.plot(UTILIZATIONS, [maximum_grade_pct(0.2, u, 0.02) for u in UTILIZATIONS], "o-")
    ax.axhline(12, ls="--", color="0.4", label="12% test grade")
    ax.legend()
    save(fig, "traction_comparison")

    fig, ax = chart("Synthetic hill starts · μ = 0.20, utilization = 0.80", "Stop", "Force (kN)")
    stops = frames["hill_start"].query("scenario_id in ['D_G','D_H']")
    for offset, field in ((-0.18, "required"), (0.18, "available")):
        ax.bar(
            np.arange(2) + offset,
            stops[f"hill_start_{field}_force_n"] / 1000,
            0.36,
            label=field.title(),
        )
    ax.set_xticks([0, 1], ["Road G · 320 m · 12%", "Road H · 200 m · flat"])
    ax.legend(loc="upper center", ncol=2)
    ax.set_ylim(0, 3)
    save(fig, "hill_start")

    fig, ax = chart(
        "Synthetic braking · 10 m/s, μ = 0.30, Crr = 0",
        "Grade (%)",
        "Mechanical braking distance (m)",
    )
    b = frames["braking"].query("braking_status == 'finite'")
    ax.semilogy(b.grade_pct, b.braking_distance_m, ".-")
    ax.axvspan(-40, -30, color="0.8", alpha=0.6, label="No finite stop")
    ax.legend()
    save(fig, "braking")

    fig, ax = chart(
        "Synthetic cornering · 5 m/s on level ground",
        "Absolute curvature (1/m)",
        "Lateral acceleration (m/s²)",
    )
    k = 1 / np.array([np.inf, 100, 50, 30, 15])
    ax.plot(k, [lateral_acceleration(5, x) for x in k], "o-", label="Demand")
    limit = dynamics(BASE, fixed_friction(0.2), Assumptions(0.8, 0), 0, 0, 5)
    ax.axhline(
        limit["lateral_acceleration_available_mps2"], ls="--", color="0.4", label="μ = 0.20 limit"
    )
    ax.legend()
    save(fig, "cornering")

    fig, ax = chart(
        "Synthetic normalized force ellipse", "Longitudinal utilization", "Lateral utilization"
    )
    t = np.linspace(0, np.pi / 2, 201)
    ax.plot(np.cos(t), np.sin(t), color="0.4")
    for x, y in ELLIPSE_POINTS:
        ax.scatter(x, y, s=48)
        ax.annotate(
            f"U = {combined_utilization(x, y):.3f}",
            (x, y),
            xytext=(-64, -12) if x == 0.6 else (-24, 10),
            textcoords="offset points",
        )
    ax.set_aspect("equal")
    save(fig, "friction_ellipse")


def spatial(frames, samples):
    fig, ax = chart(
        "Synthetic winter route · 30 km/h", "Distance (m)", "Normalized traction margin"
    )
    p = frames["dynamics_profiles"]
    for name in ("fwd_sedan", "awd_crossover", "awd_crossover_winter"):
        r = p[p.scenario_id == f"I_{name}_30"]
        ax.stairs(
            r.normalized_traction_margin,
            np.r_[r.start_distance_m, 1000],
            baseline=None,
            label=name.replace("_", " ").upper(),
        )
    ax.axhline(0, color="0.4", ls="--")
    ax.legend(fontsize=8)
    save(fig, "route_dynamics")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    fig.suptitle("Synthetic tire uncertainty · 2,000 shared draws at 30 km/h")
    labels = (
        "Available traction (N)",
        "Normalized traction margin",
        "Climbing grade (%)",
        "Braking distance (m)",
        "Combined utilization",
    )
    for ax, key, label in zip(axes.flat, METRICS, labels):
        ax.hist(samples[0][key], bins=25)
        ax.set(xlabel=label, ylabel="Trials at 500 m")
    ax = axes.flat[-1]
    dist = samples[3]["braking_distance_m"]
    ax.bar(
        ["Finite", "No finite stop"],
        [np.isfinite(dist).sum(), np.isposinf(dist).sum()],
        color=["#38698a", "#ac5c34"],
    )
    ax.set(xlabel="Separate −30% grade control", ylabel="Trials")
    save(fig, "uncertainty")


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    frames, samples = export()
    controls(frames)
    spatial(frames, samples)
    print(
        frames["route_features"][
            [
                "scenario_id",
                "min_normalized_traction_margin",
                "max_combined_utilization",
                "dynamics_coverage_ratio",
            ]
        ].to_string(index=False)
    )
