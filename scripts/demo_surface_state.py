import json
from dataclasses import asdict, fields
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from slopeaware.simulation.surface_state import spatial_experiment, surface_experiments
from slopeaware.surface.classification import classify
from slopeaware.surface.features import surface_state_features
from slopeaware.weather.features import weather_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BLUE, ORANGE, TEAL, PURPLE = "#165981", "#b55522", "#167667", "#75468a"


def state_row(s):
    row = asdict(s)
    row.pop("parameters")
    for key in (
        "fresh_snow_depth_cm",
        "packed_snow_depth_cm",
        "total_snow_depth_cm",
        "ice_thickness_mm",
        "total_surface_water_equivalent_mm",
        "liquid_water_fraction",
    ):
        row[key] = getattr(s, key)
    return row | classify(s)


def sensitivity():
    rows = []
    for minutes in (1, 5, 15, 30, 60):
        histories = {
            key: case.run() for key, case in surface_experiments(minutes).items() if key != "K"
        }
        histories.update({f"J_{a:g}": rows for a, rows in spatial_experiment(minutes)[-1].items()})
        for key, history in histories.items():
            s = history[-1].state
            rows.append(
                dict(
                    scenario_id="J" if key.startswith("J_") else key,
                    road_id=key,
                    timestamp=s.timestamp,
                    timestep_minutes=minutes,
                    final_snow_swe_mm=s.fresh_snow_swe_mm + s.packed_snow_swe_mm,
                    final_liquid_water_mm=s.liquid_water_mm,
                    final_ice_swe_mm=s.ice_swe_mm,
                    final_surface_temperature_c=s.surface_temperature_c,
                    cumulative_runoff_mm=s.cumulative_runoff_mm,
                    max_water_mass_balance_error_mm=max(
                        abs(row.water_mass_balance_error_mm) for row in history
                    ),
                    max_cumulative_error_mm=max(
                        abs(row.cumulative_water_mass_balance_error_mm) for row in history
                    ),
                )
            )
    return pd.DataFrame(rows)


def export(cases, histories, spatial, steps, root=ROOT):
    raw = root / "data/raw"
    processed = root / "data/processed"
    road, profile, geometry, weather, j = spatial
    initial, actions, states, balances = [], [], [], []

    def append(key, road_id, w, history, assumption, material="unspecified", a=None, b=None):
        first = history[0].state
        stats = weather_features(w, w.timestamp[-1])
        ids = dict(scenario_id=key, road_id=road_id)
        initial.append(
            ids
            | state_row(first)
            | dict(
                parameters=json.dumps(asdict(first.parameters)),
                assumption=assumption,
                material=material,
                start_distance_m=a,
                end_distance_m=b,
                weather_id=w.metadata["scenario"],
                snow_to_liquid_ratio=w.snow_to_liquid_ratio,
                precipitation_coverage_ratio=stats["precipitation_coverage_ratio"],
                temperature_coverage_ratio=stats["temperature_coverage_ratio"],
            )
        )
        for row in history:
            s = row.state
            stamp = ids | dict(timestamp=s.timestamp, status=row.status)
            for action in row.actions:
                actions.append(stamp | dict(action=action, assumption=assumption))
            states.append(stamp | state_row(s))
            balances.append(
                stamp
                | {
                    f.name: getattr(row, f.name)
                    for f in fields(row)
                    if f.name not in ("state", "status", "actions")
                }
            )

    for key, case in cases.items():
        append(key, key, case.weather, histories[key], case.assumption)
    for section in road.intervals:
        a = section.start_distance_m
        append(
            "J",
            f"J_{a:g}",
            weather,
            j[a],
            "Shared snow forcing and removal fractions",
            section.surface_material.value,
            a,
            section.end_distance_m,
        )
    snapshot = {key: h[-1].state for key, h in j.items()}
    segments, route = surface_state_features(road, profile, geometry, snapshot)
    ids = dict(scenario_id="J", road_id="J", timestamp=weather.timestamp[-1])
    for folder in (raw, processed):
        folder.mkdir(exist_ok=True, parents=True)
    for path, rows in [
        (raw / "synthetic_surface_initial_states.csv", initial),
        (raw / "synthetic_maintenance_events.csv", actions),
        (processed / "surface_state_history.csv", states),
        (processed / "surface_state_segment_features.csv", [ids | s for s in segments]),
        (processed / "surface_state_route_features.csv", [ids | route]),
        (processed / "surface_mass_balance.csv", balances),
        (processed / "surface_timestep_sensitivity.csv", steps),
    ]:
        pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(states), pd.DataFrame(balances)


def panel(title, ylabel, xlabel="Elapsed time (h)"):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.set_title(title, loc="left", pad=14)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8ec")
    ax.margins(x=0.01)
    return fig, ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=220)
    plt.close(fig)


def figures(cases, states, balances, spatial, steps):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "legend.frameon": False,
            "text.color": "#17364a",
            "axes.labelcolor": "#17364a",
            "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, TEAL, PURPLE]),
        }
    )

    def hours(timestamps):
        return (timestamps - timestamps.iloc[0]).dt.total_seconds() / 3600

    def plot(ax, key, field, label, **kwargs):
        selected = states[states.road_id == key]
        ax.plot(hours(selected.timestamp), selected[field], label=label, lw=2, **kwargs)

    fig, ax = panel("G   ·   Rain followed by cooling", "Temperature (°C)")
    w = cases["G_low"].weather
    ax.plot(
        (w.timestamp - w.timestamp[0]).total_seconds() / 3600,
        w.air_temperature_c,
        ls="--",
        label="Air",
        color="0.4",
    )
    for key, label in [("G_high", "Fast drainage"), ("G_low", "Slow drainage")]:
        plot(ax, key, "surface_temperature_c", label)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.legend()
    save(fig, "surface_temperature.png")

    fig, ax = panel("B   ·   Six hours of snowfall", "Snow depth (cm)")
    plot(ax, "B", "fresh_snow_depth_cm", "Fresh")
    plot(ax, "B", "packed_snow_depth_cm", "Packed")
    ax.set_xlim(40, 48)
    ax.legend()
    save(fig, "snow_accumulation.png")

    fig, ax = panel("C   ·   Complete compaction at fixed 12 mm SWE", "Physical depth (cm)", "")
    c = states[states.road_id == "C"]
    for field, label, color in [
        ("fresh_snow_depth_cm", "Fresh", BLUE),
        ("packed_snow_depth_cm", "Packed", TEAL),
    ]:
        ax.bar(
            ["Initial", "After transfer"],
            c[field].iloc[[0, -1]],
            color=color,
            width=0.45,
            label=label,
        )
    ax.legend()
    save(fig, "snow_compaction.png")

    for name, keys, title in [
        ("freezing_and_melting", ("E", "F"), "Energy-limited phase changes"),
        ("road_surface_evolution", ("G_high", "G_low"), "Water partition after rainfall"),
    ]:
        fig, axes = plt.subplots(
            2, 1, figsize=(9, 6), layout="constrained", sharex=True, sharey=True
        )
        fig.suptitle(title)
        for ax, key in zip(axes, keys):
            for field, label in [("ice_swe_mm", "Ice"), ("liquid_water_mm", "Liquid")]:
                plot(ax, key, field, label)
            if key.startswith("G"):
                plot(ax, key, "cumulative_runoff_mm", "Runoff", ls="--")
            ax.set_ylabel("Water equivalent (mm)")
            ax.set_title(
                {
                    "E": "E   ·   Melting",
                    "F": "F   ·   Freezing",
                    "G_high": "G   ·   Fast drainage",
                    "G_low": "G   ·   Slow drainage",
                }[key],
                loc="left",
                fontsize=11,
            )
            ax.grid(axis="y", color=".9")
            ax.legend(loc="upper left" if key.startswith("G") else "center left", ncol=3)
        axes[-1].set_xlabel("Elapsed time (h)")
        save(fig, name + ".png")

    fig, ax = panel("H   ·   Identical snowfall, different plow times", "Snow depth (cm)")
    for key, color in [("H1", BLUE), ("H2", ORANGE)]:
        case = cases[key]
        when = (case.events[0].timestamp - case.initial.timestamp).total_seconds() / 3600
        plot(
            ax,
            key,
            "total_snow_depth_cm",
            f"{key}   Plow at hour {when:g}",
            color=color,
            ls="--" if key == "H2" else "-",
        )
        ax.axvline(when, color=color, ls=":", lw=1.5)
    ax.set_xlim(34, 48)
    ax.legend()
    save(fig, "plowing_comparison.png")

    road, _, _, _, histories = spatial
    fig, ax = panel(
        "J   ·   Snow depth by road section", "Snow depth (cm)", "Horizontal distance (m)"
    )
    for section, color in zip(road.intervals, [BLUE, TEAL, ORANGE]):
        a, b = section.start_distance_m, section.end_distance_m
        depth = histories[a][-1].state.total_snow_depth_cm
        ax.fill_between([a, b], 0, depth, color=color, alpha=0.18)
        ax.hlines(depth, a, b, color=color, lw=3)
        ax.text(
            (a + b) / 2, depth / 2, f"{section.surface_material.title()}\n{depth:g} cm", ha="center"
        )
    ax.set(xticks=[0, 200, 400, 600, 700, 900, 1000], xlim=(0, 1000))
    save(fig, "spatial_surface_conditions.png")

    fig, ax = panel("G   ·   Cumulative water balance residual", "Residual (10⁻¹⁵ mm)")
    for key, label in [("G_high", "Fast drainage"), ("G_low", "Slow drainage")]:
        rows = balances[balances.road_id == key]
        ax.plot(
            hours(rows.timestamp), rows.cumulative_water_mass_balance_error_mm * 1e15, label=label
        )

    ax.legend()
    save(fig, "water_mass_balance.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle("G   ·   Final ice relative to the one-minute simulation")
    for ax, key, title in zip(axes, ["G_high", "G_low"], ["Fast drainage", "Slow drainage"]):
        data = steps[steps.road_id == key]
        v = data.final_ice_swe_mm
        ax.plot(data.timestep_minutes, v - v.iloc[0], marker="o")
        ax.set(
            title=title,
            xlabel="Integration step (min)",
            xticks=data.timestep_minutes,
            ylabel="Change in ice SWE (mm)",
        )
        ax.grid(axis="y", color=".9")
    save(fig, "timestep_sensitivity.png")


def main():
    cases = surface_experiments()
    histories = {k: v.run() for k, v in cases.items()}
    spatial = spatial_experiment()
    steps = sensitivity()
    states, balances = export(cases, histories, spatial, steps)
    figures(cases, states, balances, spatial, steps)
    print(
        states.groupby("road_id")
        .tail(1)[
            [
                "road_id",
                "condition",
                "total_snow_depth_cm",
                "liquid_water_mm",
                "ice_swe_mm",
                "cumulative_runoff_mm",
            ]
        ]
        .to_string(index=False)
    )
    for key in ("G_high", "G_low"):
        history = histories[key]
        first = next(i for i, r in enumerate(history) if r.state.ice_swe_mm > 1e-9)
        print(
            key,
            "before freezing",
            history[first - 1].state.timestamp,
            history[first - 1].state.liquid_water_mm,
        )


if __name__ == "__main__":
    main()
