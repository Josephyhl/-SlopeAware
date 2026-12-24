from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.risk.benchmark import convergence
from slopeaware.risk.constraints import PHYSICAL
from slopeaware.risk.monte_carlo import Settings
from slopeaware.simulation.accessibility import cases, control, fixture
from slopeaware.simulation.vehicle import SPEEDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data/processed"
LABELS = ["FWD sedan", "AWD crossover", "AWD crossover · winter", "AWD SUV · winter", "RWD sedan"]


def runs():
    for case in cases():
        yield case.metadata(), case.run()
    for seed in (103, 917):
        case = control("C", Settings(random_seed=seed))
        yield case.metadata() | dict(scenario_id=f"C_{seed}"), case.run()
    for key in ("E", "F"):
        yield fixture(key)


def export():
    routes = []
    frames = {"segment_targets": [], "stop_targets": [], "constraint_summary": []}
    for meta, result in runs():
        routes.append(meta | result.route)
        for name, table in zip(
            frames, (result.segments, result.stops, result.summary), strict=True
        ):
            if not table.empty:
                frames[name].append(table.assign(**meta))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    tables["route_targets"] = pd.DataFrame(routes)
    tables["convergence"] = pd.DataFrame(convergence())
    for name, table in tables.items():
        table.to_csv(DATA / f"accessibility_{name}.csv", index=False)
    return tables


def chart(title, x, y):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.set(title=f"Synthetic · {title}", xlabel=x, ylabel=y)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"accessibility_{name}.png", dpi=220)
    plt.close(fig)


def comparisons(routes):
    winter = routes[routes.scenario_id.str.startswith("I_")]
    fig, ax = chart(
        "Winter route · paired trials", "Experimental speed (km/h)", "Route exceedance rate"
    )
    for (name, rows), label, style in zip(
        winter.groupby("vehicle_id", sort=False),
        LABELS,
        ("o-", "^-", "s-", "x--", "+--"),
        strict=True,
    ):
        ax.plot(rows.speed_kmh, rows.route_exceedance_rate, style, label=label)
    ax.set(xticks=SPEEDS, ylim=(-0.03, 1.05))
    ax.legend(fontsize=8)
    save(fig, "vehicle_comparison")

    fig, ax = chart("Constraint exceedance · 30 km/h", "Constraint", "Vehicle")
    data = winter[winter.speed_kmh == 30][[k + "_exceedance_rate" for k in PHYSICAL]].to_numpy()
    ax.grid(False)
    img = ax.imshow(data, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{v:.3f}" if np.isfinite(v) else "Unknown",
            ha="center",
            va="center",
            color="white" if v > 0.55 else "black",
        )
    ax.set_xticks(range(5), [k.replace("_", " ").title() for k in PHYSICAL])
    ax.set_yticks(range(5), LABELS)
    fig.colorbar(img, ax=ax, label="Simulated rate")
    save(fig, "constraint_breakdown")

    fig, ax = chart(
        "Wilson 95% intervals · FWD sedan", "Experimental speed (km/h)", "Route exceedance rate"
    )
    rows = winter[winter.vehicle_id == "fwd_sedan"]
    y = rows.route_exceedance_rate
    ax.errorbar(
        rows.speed_kmh,
        y,
        yerr=[y - rows.route_wilson_low, rows.route_wilson_high - y],
        fmt="o",
        capsize=5,
    )
    ax.set(xticks=SPEEDS, ylim=(-0.03, 1.03))
    save(fig, "uncertainty")

    fig, ax = chart(
        "Shared and independent friction", "Two critical intervals", "Route exceedance rate"
    )
    d = routes.set_index("scenario_id").loc[["D1", "D2"]]
    y = d.route_exceedance_rate
    ax.bar(
        [0, 1],
        y,
        yerr=[y - d.route_wilson_low, d.route_wilson_high - y],
        capsize=6,
        label="Monte Carlo with 95% Wilson intervals",
        width=0.55,
    )
    ax.scatter(
        [0, 1], [0.2, 0.36], marker="_", s=700, color="#ed8529", label="Analytical", zorder=4
    )
    ax.set_xticks([0, 1], ["Shared draw", "Independent control"])
    ax.legend()
    save(fig, "spatial_correlation")

    fig, (ax, missing) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle("Synthetic · spatial exposure and incomplete observation")
    ax.set(title="J · both route rates equal 1", ylabel="Expected exceeded distance (m)")
    fixture_row = routes.set_index("scenario_id").loc["F"]
    counts = fixture_row[
        [
            "route_exceeded_sample_count",
            "full_non_exceedance_count",
            "partial_exceedance_count",
            "unresolved_count",
        ]
    ]
    missing.barh(
        ["Full exceedance", "Full non-exceedance", "Partial exceedance", "Unresolved"],
        counts.to_numpy(float),
        color=["#305f88", "#45837f", "#c07b32", "#90959b"],
    )
    missing.set(title="F · missing interval control", xlabel="Trials", xticks=[0, 1], xlim=(0, 1.1))
    bars = ax.bar(
        ["J1 · short section", "J2 · long section"],
        routes.set_index("scenario_id").loc[["J1", "J2"]].expected_exceeded_distance_m,
        width=0.55,
    )
    ax.bar_label(bars, fmt="%.0f m")
    ax.set_ylim(0, 340)
    save(fig, "exposure_comparison")


def spatial(segments):
    p = segments[segments.scenario_id == "I_fwd_sedan_30"]
    fig, ax = chart("FWD sedan · 30 km/h", "Distance (m)", "Interval exceedance rate")
    for category in ("", "traction_", "cornering_", "combined_"):
        rate = p["interval_" + category + "exceedance_rate"]
        ax.stairs(
            rate,
            np.r_[p.start_distance_m, p.end_distance_m.iloc[-1]],
            baseline=None,
            label=category.strip("_").title() or "Any",
            ls="--" if category == "combined_" else "-",
        )
    ax.legend()
    ax.set_ylim(-0.03, 1.04)
    save(fig, "route_profile")

    fig, ax = chart("Critical intervals · FWD sedan", "Distance (m)", "Experimental speed (km/h)")
    rows = segments[segments.scenario_id.str.startswith("I_fwd_sedan_")]
    grid = rows.pivot(
        index="speed_kmh", columns="start_distance_m", values="interval_exceedance_rate"
    )
    ax.grid(False)
    img = ax.pcolormesh(
        np.r_[grid.columns, 1000],
        np.arange(6),
        grid.values,
        vmin=0,
        vmax=1,
        cmap=plt.get_cmap("viridis").with_extremes(bad="lightgrey"),
    )
    ax.set_yticks(np.arange(5) + 0.5, SPEEDS)
    fig.colorbar(img, ax=ax, label="Interval exceedance rate")
    save(fig, "critical_segments")


def convergence_plot(table):
    fig, ax = chart(
        "Nested samples · analytical control C", "Trials (log scale)", "Route exceedance rate"
    )
    n = table.n_samples
    ax.semilogx(n, table.route_exceedance_rate, "o-", label="Monte Carlo")
    ax.fill_between(
        n, table.route_wilson_low, table.route_wilson_high, alpha=0.2, label="Wilson 95%"
    )
    ax.axhline(0.2, ls="--", color="#ae4d1c", label="Analytical")
    ax.legend()
    save(fig, "convergence")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    tables = export()
    comparisons(tables["route_targets"])
    spatial(tables["segment_targets"])
    convergence_plot(tables["convergence"])
    print(
        tables["route_targets"][
            [
                "scenario_id",
                "route_exceedance_rate",
                "route_coverage_ratio",
                "expected_exceeded_distance_m",
            ]
        ].to_string(index=False)
    )
