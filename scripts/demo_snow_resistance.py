from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slopeaware.simulation.snow_resistance import (
    controls,
    route_runs,
    sensitivity_rows,
    uncertainty_runs,
)
from slopeaware.simulation.vehicle import winter_road

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs"


def save(fig, name):
    fig.savefig(OUT / f"snow_{name}.png", dpi=220)
    plt.close(fig)


def chart(title, x, y):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.set(title=f"Synthetic · {title}", xlabel=x, ylabel=y)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    return fig, ax


def control_plots(c, s):
    linear = c[c.experiment == "A"]
    fig, ax = chart(
        "Linear displacement at 10 kN normal load", "Fresh depth (cm)", "Resistance (N)"
    )
    ax.plot(linear.total_snow_depth_cm, linear.total_additional_snow_resistance_n)
    ax.fill_between(
        linear.total_snow_depth_cm,
        linear.lower_scenario_bound_n,
        linear.upper_scenario_bound_n,
        alpha=0.18,
        label="±25% scenario range",
    )
    ax.legend()
    save(fig, "resistance_depth")
    fig, ax = chart("Depth exponents at 10 kN normal load", "Fresh depth (cm)", "Resistance (N)")
    for p, rows in c[c.experiment.isin(["A", "B"])].groupby("p_fresh"):
        ax.plot(
            rows.total_snow_depth_cm, rows.total_additional_snow_resistance_n, label=f"p = {p:g}"
        )
    ax.legend()
    save(fig, "resistance_exponents")
    fig, ax = chart("Underbody interaction at 20 cm depth", "Clearance (mm)", "Resistance (N)")
    rows = c[c.experiment == "C"]
    ax.plot(rows.ground_clearance_mm, rows.undercarriage_resistance_n, "o-")
    ax.text(0.98, 0.9, "Missing clearance → unknown force", transform=ax.transAxes, ha="right")
    save(fig, "clearance_comparison")
    fig, ax = chart("Climbing equilibrium", "Fresh depth (cm)", "Theoretical grade (%)")
    rows = s[s.experiment == "D_H"]
    ax.plot(rows.input_value, rows.theoretical_grade_pct, label="Climbing capability")
    ax.axhline(12, color="0.35", ls="--", label="12% road · zero margin")
    ax.legend()
    save(fig, "climbing_capacity")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    fig.suptitle("Synthetic · 12 mm snow water equivalent on a 12% grade")
    fixed = c[c.experiment == "E_fixed"]
    registry = c[c.experiment == "E_registry"]
    x = np.arange(len(fixed))
    axes[0].bar(x, fixed.snow_resistance_n)
    axes[0].set_ylabel("Displacement resistance (N)")
    for offset, frame, label in ((-0.18, fixed, "Fixed μ"), (0.18, registry, "Phase 6A")):
        axes[1].bar(x + offset, frame.net_traction_margin_n, 0.36, label=label)
    axes[1].text(2, 150, "Unknown", ha="center", fontsize=9)
    axes[1].set_xlim(-0.5, 2.5)
    axes[1].set_ylabel("Net traction margin (N)")
    axes[1].axhline(0, color="0.35", lw=0.8)
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(x, fixed.composition.str.title())
    save(fig, "compaction_resistance")


def heatmaps(s):
    for label, name, y, metric, title, threshold in (
        (
            "I1",
            "grade",
            "Road grade (%)",
            "normalized_traction_margin",
            "Normalized traction margin",
            0,
        ),
        (
            "I2",
            "friction",
            "Traction coefficient",
            "combined_utilization",
            "Combined utilization",
            1,
        ),
        (
            "I3",
            "clearance",
            "Ground clearance (mm)",
            "undercarriage_resistance_n",
            "Underbody force (N)",
            None,
        ),
        (
            "I4",
            "utilization",
            "Traction utilization",
            "theoretical_grade_pct",
            "Climbing grade (%)",
            12,
        ),
    ):
        grid = s[s.experiment == label].pivot(
            index="second_value", columns="input_value", values=metric
        )
        fig, ax = chart(title, "Fresh depth (cm)" if label != "I4" else "Fresh coefficient", y)
        ax.grid(False)
        cmap = plt.get_cmap("viridis").with_extremes(bad="lightgrey")
        img = ax.pcolormesh(grid.columns, grid.index, grid.values, cmap=cmap, shading="nearest")
        fig.colorbar(img, ax=ax)
        if threshold is not None:
            ax.contour(grid.columns, grid.index, grid.values, levels=[threshold], colors="white")
            ax.plot([], [], color="white", label=f"Boundary = {threshold}")
            ax.legend(facecolor="#344557", labelcolor="white", loc="upper right")
        if grid.isna().any().any():
            ax.set_title(f"Synthetic · {title} · grey = flat infeasible")
        save(fig, name + "_heatmap")


def routes(road):
    summaries = []
    fig, ax = chart("Road J · FWD sedan at 30 km/h", "Distance (m)", "Normalized traction margin")
    with (DATA / "snow_resistance_profiles.csv").open("w") as file:
        for meta, rows, summary in route_runs(road):
            frame = pd.DataFrame([meta | r for r in rows])
            frame.to_csv(file, index=False, header=not summaries)
            summaries.append(summary)
            if meta["vehicle_id"] == "fwd_sedan" and meta["speed_kmh"] == 30:
                strategy = meta["resistance_strategy"]
                ax.stairs(
                    frame.normalized_traction_margin,
                    np.r_[frame.start_distance_m, 1000],
                    baseline=None,
                    label=strategy.title(),
                    ls="--" if strategy == "underbody" else "-",
                )
    ax.axhline(0, color=".4", lw=1)
    ax.legend(fontsize=8, ncol=2)
    save(fig, "route_comparison")
    return pd.DataFrame(summaries)


def uncertainty(road):
    records = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle("Synthetic · 2,000 draws per group at 30 km/h")
    for record, values in uncertainty_runs(road):
        records.append(record)
        if record["site"] not in ("500", "deep"):
            continue
        ax = axes[int(record["site"] == "deep")]
        ax.hist(
            values["normalized_traction_margin"],
            bins=np.linspace(-0.2, 0.2, 101),
            histtype="step",
            log=True,
            lw=1.6,
            label=record["group"].title(),
        )
    for ax, title in zip(axes, ("Road J · 500 m", "20 cm mixed-depth control")):
        ax.axvline(0, color=".4", ls="--")
        ax.set(title=title, xlabel="Normalized traction margin", ylabel="Trials (log scale)")
        ax.legend()
    save(fig, "uncertainty")
    return pd.DataFrame(records)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    c = pd.DataFrame(controls())
    s = pd.DataFrame(sensitivity_rows())
    for frame in (c, s):
        frame.insert(0, "scenario_id", frame.experiment + "_" + frame.index.astype(str))
    control_plots(c, s)
    heatmaps(s)
    road = winter_road()
    routes_table = routes(road)
    mc = uncertainty(road)
    for name, frame in (
        ("vehicle_comparison", c),
        ("sensitivity", s),
        ("route_features", routes_table),
        ("uncertainty", mc),
    ):
        frame.to_csv(DATA / f"snow_resistance_{name}.csv", index=False)
    print(
        routes_table.query("speed_kmh==30")[
            [
                "scenario_id",
                "min_normalized_traction_margin",
                "max_combined_utilization",
                "max_snow_resistance_n",
                "dynamics_coverage_ratio",
            ]
        ].to_string(index=False)
    )
    print(
        mc[
            [
                "scenario_id",
                "combined_exceeded_fraction_of_known",
                "unknown_scenario_fraction",
                "no_finite_stop_fraction",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
