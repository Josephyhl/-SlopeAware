from pathlib import Path

import pandas as pd

from slopeaware.risk.benchmark import measure
from slopeaware.simulation.accessibility import winter_case
from slopeaware.simulation.vehicle import VEHICLES, winter_road


def main():
    road = winter_road()
    frame = pd.DataFrame([measure(winter_case(road, name)) for name in VEHICLES])
    for n in (1000, 10000, 100000):
        frame[f"estimated_seconds_for_{n}"] = frame.runtime_s * n
        print(f"{n:,} configurations extrapolated at {frame.runtime_s.mean() * n / 3600:.3f} hours")
    data = Path(__file__).resolve().parents[1] / "data/processed"
    data.mkdir(parents=True, exist_ok=True)
    frame.to_csv(data / "accessibility_benchmarks.csv", index=False)
    print(
        frame[["vehicle_id", "runtime_s", "seconds_per_1000", "peak_traced_mib"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
