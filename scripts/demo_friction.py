from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.friction.features import friction_features
from slopeaware.friction.model import estimate_friction, friction_force
from slopeaware.friction.parameters import ASPHALT, DIRECTIONS, Band
from slopeaware.friction.tires import DEVICES, TIRES, TireConfiguration
from slopeaware.friction.uncertainty import sample_bands
from slopeaware.simulation.friction import example_states, spatial_cases
from slopeaware.surface.classification import classify

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, TEAL = "#185980", "#af4c1b", "#167567"


def comparisons():
    states = example_states()
    rows = []

    def add(group, tire, material, condition, device="none"):
        state = states[condition]
        for mode in ("evidence_only", "synthetic"):
            estimate = estimate_friction(
                TireConfiguration(tire, device), material, state, mode=mode
            )
            rows.append(
                dict(
                    scenario_id=f"{group}_{mode}_{tire}_{device}_{material}_{condition}",
                    experiment=group,
                    road_id=f"{material}_{condition}",
                    mode=mode,
                    tire_type=tire,
                    traction_device=device,
                    surface_material=material,
                    surface_temperature_c=state.surface_temperature_c,
                    **classify(state),
                    fresh_snow_depth_cm=state.fresh_snow_depth_cm,
                    packed_snow_depth_cm=state.packed_snow_depth_cm,
                    liquid_water_mm=state.liquid_water_mm,
                    ice_thickness_mm=state.ice_thickness_mm,
                    **estimate.as_record(),
                )
            )

    for tire in TIRES[:-1]:
        for condition in ASPHALT:
            add("B", tire, "asphalt", condition)
    for condition in ("dry", "wet", "fresh_snow", "packed_snow", "ice", "mixed"):
        add("C", "all_season", "asphalt", condition)
    for condition in ("dry", "wet"):
        add("C", "all_season", "gravel", condition)
    for device in DEVICES[:-1]:
        for condition in ("fresh_snow", "packed_snow", "ice", "slush", "dry"):
            add("D", "all_season", "asphalt", condition, device)
    return pd.DataFrame(rows)


def sensitivity():
    states = example_states()
    rows = []
    for field, kind, values in [
        ("surface_temperature_c", "ice", [-25, -20, -15, -10, -5, -2, 0, 2]),
        ("fresh_snow_depth_cm", "fresh_snow", [1, 2, 4, 6, 8, 10, 12]),
        ("ice_thickness_mm", "ice", [0.1, 0.25, 0.5, 1, 2, 3]),
        ("liquid_water_mm", "wet", [0.1, 0.25, 0.5, 1, 2, 3]),
    ]:
        for x in values:
            s = states[kind]
            if field == "ice_thickness_mm":
                s = replace(s, ice_swe_mm=x * s.parameters.ice_density_kg_m3 / 1000)
            elif field == "fresh_snow_depth_cm":
                s = replace(s, fresh_snow_swe_mm=x * s.parameters.fresh_density_kg_m3 / 100)
            else:
                s = replace(s, **{field: x})
            estimate = estimate_friction(
                TireConfiguration("all_season"), "asphalt", s, mode="synthetic"
            )
            rows.append(
                dict(
                    scenario_id=f"S_{field}_{x}",
                    road_id="asphalt_" + kind,
                    tire_type="all_season",
                    traction_device="none",
                    surface_material="asphalt",
                    condition=classify(s)["condition"],
                    variable=field,
                    value=x,
                    **estimate.as_record(),
                )
            )
    return pd.DataFrame(rows)


def spatial_tables():
    profiles, segments, routes = [], [], []
    for key, args in spatial_cases():
        intervals = args[0]
        parts, route = friction_features(*args, segment_length_m=73)
        first = intervals[0]
        common = dict(
            scenario_id=key,
            road_id=first.road_id,
            analysis_time=first.state.timestamp,
            tire_type=first.tire.tire_type,
            traction_device=first.tire.traction_device,
            parameter_source=first.estimate.parameter_source,
            source_reference=first.estimate.source_reference,
            calibration_status=first.estimate.calibration_status,
        )
        profiles.extend(dict(scenario_id=key, **i.as_record()) for i in intervals)
        segments.extend(common | s for s in parts)
        weights = [i.end_distance_m - i.start_distance_m for i in intervals]
        for direction in DIRECTIONS:
            bands = [getattr(i.estimate, direction) for i in intervals]
            for bound in ("lower_bound", "upper_bound"):
                data = [getattr(b, bound) for b in bands]
                route[f"avg_mu_{direction}_{bound}"] = (
                    np.average(data, weights=weights) if None not in data else np.nan
                )
        routes.append(common | route)
    return tuple(pd.DataFrame(items) for items in (profiles, segments, routes))


def export(root=ROOT):
    processed = root / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)
    profiles, segments, routes = spatial_tables()
    draws = sample_bands([Band(0.30, 0.20, 0.40)], samples=10000, seed=42)[:, 0]
    samples = pd.DataFrame(
        dict(
            scenario_id="H",
            road_id="synthetic_H",
            sample_id=np.arange(len(draws)),
            parameter_source="fixture:H",
            calibration_status="synthetic",
            distribution="uniform",
            seed=42,
            central=0.30,
            lower_bound=0.20,
            upper_bound=0.40,
            mu_traction=draws,
        )
    )
    tables = dict(
        profiles=profiles,
        segment_features=segments,
        route_features=routes,
        tire_comparison=comparisons(),
        uncertainty=samples,
        sensitivity=sensitivity(),
    )
    for name, table in tables.items():
        table.to_csv(processed / f"friction_{name}.csv", index=False)
    return tables


def figures(tables, root=ROOT):
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "text.color": "#18374a",
            "axes.labelcolor": "#18374a",
            "legend.frameon": False,
            "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, TEAL, "#82579b", "#647331"]),
        }
    )

    def save(fig, name):
        fig.savefig(output / (name + ".png"), dpi=220)
        plt.close(fig)

    table = tables["tire_comparison"]
    b = table.query("experiment=='B' and mode=='synthetic'")
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    for i, (tire, group) in enumerate(b.groupby("tire_type", sort=False)):
        x = np.arange(len(group)) + (i - 2) * 0.14
        ax.errorbar(
            x,
            group.mu_traction,
            yerr=[
                group.mu_traction - group.mu_traction_lower_bound,
                group.mu_traction_upper_bound - group.mu_traction,
            ],
            marker="o",
            capsize=3,
            ls="none",
            label=tire.replace("_", " "),
            ms=5,
        )
    ax.set_xticks(range(len(ASPHALT)), [c.replace("_", " ") for c in ASPHALT])
    ax.set(
        ylabel="Peak traction μ (dimensionless)",
        ylim=(0, 1.17),
        title="Synthetic asphalt scenarios   ·   points and scenario bounds",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.07))
    save(fig, "tire_surface_comparison")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained", sharey=True)
    for ax, d in zip(axes, DIRECTIONS):
        values = b["mu_" + d].to_numpy().reshape(5, 6)
        im = ax.imshow(values, cmap="Blues", vmin=0, vmax=0.9, aspect="auto")
        ax.set_title(d.capitalize())
        ax.set_xticks(range(6), [x.replace("_", " ") for x in ASPHALT], rotation=35, ha="right")
        ax.set_yticks(range(5), [t.replace("_", " ") for t in TIRES[:-1]])
        for (i, j), v in np.ndenumerate(values):
            ax.text(
                j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.54 else "#152a36"
            )
    fig.suptitle("Synthetic directional peaks on asphalt")
    fig.colorbar(im, ax=axes, label="μ (dimensionless)", shrink=0.8)
    save(fig, "friction_heatmap")

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.3), layout="constrained", sharex=True)
    for ax, key, label in zip(
        axes,
        ["E", "E_gap", "G_all_season"],
        [
            "E   ·   Synthetic test inputs",
            "E   ·   Final estimate withheld",
            "G   ·   All-season tire on Phase 5B snow",
        ],
    ):
        group = tables["profiles"].query("scenario_id==@key")
        for row in group.itertuples():
            a, b = row.start_distance_m, row.end_distance_m
            if np.isnan(row.mu_traction):
                ax.axvspan(a, b, facecolor=".92", hatch="///", edgecolor=".65")
                name = "Unknown"
            else:
                ax.fill_between(
                    [a, b],
                    row.mu_traction_lower_bound,
                    row.mu_traction_upper_bound,
                    color=BLUE,
                    alpha=0.18,
                )
                ax.hlines(row.mu_traction, a, b, color=BLUE, lw=3)
                name = (
                    row.surface_material if key.startswith("G") else row.condition.replace("_", " ")
                )
            ax.text((a + b) / 2, 0.72, name, ha="center", fontsize=9)
            ax.axvline(a, color=".75", ls=":", lw=1)
        ax.set(ylim=(0, 0.85), xlim=(0, 1000), ylabel="Traction μ")
        ax.set_title(label, loc="left", fontsize=11)
    axes[-1].set_xticks([0, 200, 400, 600, 700, 900, 1000])
    axes[-1].set_xlabel("Horizontal distance (m)")
    fig.suptitle("Synthetic friction profiles   ·   blue shading shows scenario bounds")
    save(fig, "friction_route_profile")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    draws = tables["uncertainty"].mu_traction
    ax.hist(draws, bins=np.linspace(0.2, 0.4, 31), color=BLUE, edgecolor="white")
    ax.axvline(0.3, color=ORANGE, ls="--", label="Central assumption")
    ax.set(
        xlabel="Traction μ (dimensionless)",
        ylabel="Sample count",
        title="10,000 synthetic uniform draws   ·   seed 42",
    )
    ax.legend(loc="upper left")
    ax.set_ylim(0, 460)
    save(fig, "friction_uncertainty")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained", sharey=True)
    devices = table.query("experiment=='D' and mode=='synthetic'")
    for ax, d in zip(axes, DIRECTIONS):
        for i, (device, group) in enumerate(devices.groupby("traction_device", sort=False)):
            ax.scatter(
                np.arange(5) + (i - 1) * 0.18,
                group["mu_" + d],
                s=45,
                label=device.replace("_", " "),
            )
        ax.set_xticks(range(5), ["fresh", "packed", "ice", "slush", "dry"])
        ax.set(title=d.capitalize(), ylim=(0, 0.9))
        ax.grid(axis="y", alpha=0.25)
        ax.text(4, 0.36, "N/A", color=".4", ha="center")
    axes[0].set_ylabel("Peak μ (dimensionless)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle(
        "Synthetic all-season   ·   dry device cases and evidence-only results unavailable"
    )
    save(fig, "traction_device_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharey=True)
    for ax, (field, group) in zip(axes.flat, tables["sensitivity"].groupby("variable", sort=False)):
        for d in DIRECTIONS:
            ax.plot(group.value, group["mu_" + d], marker=".", label=d)
        if field == "surface_temperature_c":
            for a, b in [(-25, -20), (0, 2)]:
                ax.axvspan(a, b, facecolor=".93", edgecolor=".7", hatch="///")
        labels = {
            "surface_temperature_c": "Ice surface temperature (°C)",
            "fresh_snow_depth_cm": "Fresh snow depth (cm)",
            "ice_thickness_mm": "Ice thickness (mm)",
            "liquid_water_mm": "Liquid water (mm)",
        }
        ax.set(xlabel=labels[field], ylim=(0, 0.7))
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.supylabel("Peak μ (dimensionless)")
    fig.suptitle("Synthetic all-season sensitivity   ·   hatching marks unsupported temperatures")
    save(fig, "friction_surface_sensitivity")


def main():
    print("A", [(mu, friction_force(mu, 4000)) for mu in (0.1, 0.2, 0.3, 0.4, 0.8)])
    tables = export()
    print(
        tables["route_features"][
            [
                "scenario_id",
                "avg_mu_traction",
                "known_traction_coverage_ratio",
                "min_traction_on_steep_uphill",
                "min_braking_on_steep_downhill",
                "min_lateral_friction_on_sharp_curve",
                "min_traction_at_uphill_stop",
            ]
        ].to_string(index=False)
    )
    print(tables["uncertainty"].mu_traction.describe(percentiles=[0.05, 0.5, 0.95]))
    figures(tables)


if __name__ == "__main__":
    main()
