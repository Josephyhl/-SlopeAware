import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.simulation.weather import SCENARIOS, controlled_experiments, generate_weather
from slopeaware.weather.events import detect_events
from slopeaware.weather.features import maintenance_features, weather_features
from slopeaware.weather.profile import VARIABLES, History

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BLUE = "#136589"
GOLD = "#ac551b"
TEAL = "#197065"
PURPLE = "#795297"


def export(profiles, records, root):
    samples, events, features, maintenance = [], [], [], []
    for key, p in profiles.items():
        start, end = p.timestamp[0], p.timestamp[-1]
        frame = pd.DataFrame({name: getattr(p, name) for name in VARIABLES})
        frame.insert(0, "timestamp", p.timestamp)
        frame.insert(0, "scenario_id", key)
        frame["precipitation_type"] = p.precipitation_type
        frame["snow_to_liquid_ratio"] = p.snow_to_liquid_ratio
        samples.append(frame)
        meta = p.metadata.copy()
        for event in meta.pop("events"):
            a = start + pd.Timedelta(hours=event["start_hour"])
            b = a + pd.Timedelta(hours=event["duration_hours"])
            events.append(dict(scenario_id=key, start_time=a, end_time=b, **event))
        for time, kind in detect_events(p, end):
            events.append(dict(scenario_id=key, start_time=time, end_time=time, kind=kind))
        stats = weather_features(p, end)
        features.append(
            dict(
                scenario_id=key,
                start_time=start,
                analysis_time=end,
                simulation_parameters=json.dumps(meta),
                snow_to_liquid_ratio=p.snow_to_liquid_ratio,
                **stats,
            )
        )
        if key in records:
            obs = records[key]
            maintenance.append(
                dict(
                    scenario_id=key,
                    analysis_time=end,
                    observation_time=obs.observation_time,
                    observation_source=obs.observation_source,
                    hours_since_plowing=obs.hours_since_plowing,
                    **maintenance_features(p, end, obs),
                )
            )
    raw = root / "data/raw"
    processed = root / "data/processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(features).set_index("scenario_id")
    actions = pd.DataFrame(maintenance).set_index("scenario_id")
    pd.concat(samples).to_csv(raw / "synthetic_weather_profiles.csv", index=False)
    pd.DataFrame(events).to_csv(raw / "synthetic_weather_events.csv", index=False)
    table.to_csv(processed / "weather_features.csv")
    actions.to_csv(processed / "weather_maintenance_features.csv", na_rep="unknown")
    return table, actions


def panel(rows, title):
    fig, axes = plt.subplots(
        rows, 1, sharex=True, figsize=(10, 2.25 * rows + 1), layout="constrained", squeeze=False
    )
    fig.suptitle(title, fontsize=15)
    axes[-1, 0].set_xlabel("Elapsed hours from 15 January 2025, 05:00 UTC")
    for ax in axes[:, 0]:
        ax.set(xlim=(0, 48), xticks=np.arange(0, 49, 6))
        ax.grid(axis="x", color="#dde4e7")
    return fig, axes[:, 0]


def save(fig, name):
    fig.savefig(OUT / name, dpi=220)
    plt.close(fig)


def figures(profiles, records):
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#1e3646",
            "axes.labelcolor": "#1e3646",
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "legend.frameon": False,
        }
    )
    histories = {key: History(p, p.timestamp[-1]) for key, p in profiles.items()}
    fig, axes = plt.subplots(4, 4, figsize=(14, 9), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Synthetic air temperature   ·   shaded intervals show precipitation", fontsize=16)
    for ax, name in zip(axes.flat, SCENARIOS):
        h = histories[name]
        ax.set_title(name.replace("_", " ").capitalize(), fontsize=10, loc="left")
        ax.axhline(0, c="0.6", ls="--", lw=0.9)
        ax.plot(h.t, h.temp, color=BLUE)
        for event in h.profile.metadata["events"]:
            a = event["start_hour"]
            ax.axvspan(a, a + event["duration_hours"], color="#daebe8", zorder=-1)
        ax.set(xlim=(0, 48), xticks=[0, 12, 24, 36, 48])
    fig.supxlabel("Elapsed time (h)")
    fig.supylabel("Air temperature (°C)")
    save(fig, "weather_scenarios.png")

    for name, keys, title in [
        ("temperature_history.png", "ADF", "Air temperature across controlled histories"),
        ("freeze_thaw_events.png", "DE", "Air temperature crossings at 0 °C"),
    ]:
        fig, axes = panel(len(keys), title)
        for ax, key in zip(axes, keys):
            h = histories[key]
            ax.axhline(0, ls="--", color="0.5")
            ax.plot(h.t, h.temp, c=BLUE, lw=2)
            ax.set(ylabel=f"{key}   ·   °C", ylim=(-6, 6))
            if name.startswith("freeze"):
                for time, kind in detect_events(h.profile, h.end):
                    hour = (time - h.origin).total_seconds() / 3600
                    ax.scatter(
                        hour,
                        0,
                        c=GOLD if kind == "freezing" else TEAL,
                        marker="v" if kind == "freezing" else "^",
                        s=70,
                        zorder=4,
                    )
                    ax.annotate(
                        f"{kind.capitalize()}\n{hour:g} h",
                        (hour, 0),
                        xytext=(30 if kind == "freezing" else -30, 14),
                        textcoords="offset points",
                        ha="center",
                        fontsize=9,
                    )
        save(fig, name)

    fig, axes = panel(4, "Equal snowfall totals at different times, rain and freezing rain")
    for key, color, label in [("B", BLUE, "B   Recent"), ("C", TEAL, "C   Earlier")]:
        h = histories[key]
        snow = h.values("snowfall_rate_cm_h")
        axes[0].stairs(snow, h.t, color=color, label=label, lw=2, baseline=None)
        axes[1].plot(h.t, np.r_[0, np.cumsum(snow * h.dt)], c=color, label=label, lw=2)
    axes[0].set_ylabel("Snow (cm/h)")
    axes[1].set_ylabel("New snow (cm)")
    h = histories["D"]
    axes[2].stairs(
        h.values("rainfall_rate_mm_h"), h.t, color=BLUE, label="D   Rain", baseline=None, lw=2
    )
    axes[2].set_ylabel("Rain (mm/h)")
    h = histories["F"]
    axes[3].plot(
        h.t,
        np.r_[0, np.cumsum(h.values("freezing_rain_rate_mm_h") * h.dt)],
        color=PURPLE,
        label="F   Cumulative freezing rain",
        lw=2,
    )
    axes[3].set_ylabel("Freezing rain (mm)")
    for ax in axes:
        ax.legend(loc="upper center", ncol=2, facecolor="white", frameon=True)
    save(fig, "precipitation_history.png")

    fig, axes = panel(2, "Same snowfall history, different plowing times")
    for ax, key in zip(axes, ("G1", "G2")):
        h = histories[key]
        action = h.duration - records[key].hours_since_plowing
        cumulative = np.r_[0, np.cumsum(h.dt * h.values("snowfall_rate_cm_h"))]
        ax.plot(h.t, cumulative, c="0.55", ls="--", label="Total new snow")
        ax.axvline(action, c=GOLD, ls=":", lw=2, label=f"Plowed at {action:g} h")
        select = h.t >= action
        since = cumulative[select] - np.interp(action, h.t, cumulative)
        ax.plot(h.t[select], since, c=BLUE, lw=3, label=f"Since plowing   {since[-1]:g} cm")
        ax.set(
            xlim=(32, 48), xticks=range(32, 49, 2), ylim=(-0.5, 13), ylabel=f"{key}   ·   Snow (cm)"
        )
        ax.legend(loc="upper left")
    save(fig, "weather_maintenance_comparison.png")

    h = histories["I"]
    fig, (top, bottom) = panel(2, "Scenario I   ·   42 of 48 precipitation hours observed")
    top.stairs(h.values("snowfall_rate_cm_h"), h.t, baseline=None, color=BLUE, lw=2)
    top.set_ylabel("Snow (cm/h)")
    durations = np.r_[0, np.cumsum(h.dt * np.isfinite(h.values("precipitation_rate_mm_h")))]
    bottom.plot(h.t, durations, color=TEAL, lw=2)
    bottom.set_ylabel("Observed hours")
    for ax in (top, bottom):
        ax.axvspan(
            30,
            36,
            facecolor="#dfe3e6",
            hatch="///",
            ec="0.6",
            label="Unknown precipitation",
            zorder=0,
        )
    top.legend(loc="upper left")
    save(fig, "weather_missing_data.png")


def main():
    cases, records = controlled_experiments()
    profiles = cases | {key: generate_weather(key) for key in SCENARIOS}
    table, actions = export(profiles, records, ROOT)
    print(
        table.loc[
            list(cases),
            [
                "total_snowfall_cm",
                "total_rainfall_mm",
                "total_freezing_rain_mm",
                "freezing_degree_hours",
                "freeze_thaw_cycle_count",
                "precipitation_coverage_ratio",
            ],
        ].to_string()
    )
    print(actions[["plowing_time", "snowfall_since_plowing_cm"]].to_string())
    figures(profiles, records)


if __name__ == "__main__":
    main()
