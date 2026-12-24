import tracemalloc
from time import perf_counter

from slopeaware.risk.monte_carlo import Settings
from slopeaware.simulation.accessibility import control

COUNTS = (100, 250, 500, 1000, 2000, 5000, 10000)


def measure(case):
    start = perf_counter()
    result = case.run()
    elapsed = perf_counter() - start
    tracemalloc.start()
    try:
        case.run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return (
        case.metadata()
        | result.route
        | dict(
            runtime_s=elapsed,
            seconds_per_1000=elapsed * 1000 / case.config.n_samples,
            peak_traced_mib=peak / 2**20,
        )
    )


def convergence():
    for n in COUNTS:
        yield measure(control("C", Settings(n_samples=n))) | dict(scenario_id=f"convergence_{n}")
