from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class RoadProfile:
    """Cumulative horizontal distance and elevation in meters."""

    distance_m: NDArray[np.float64]
    elevation_m: NDArray[np.float64]

    def __post_init__(self):
        for name in ("distance_m", "elevation_m"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
                raise ValueError(f"{name} requires at least two finite values in one dimension")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if self.distance_m.size != self.elevation_m.size:
            raise ValueError("Distance and elevation lengths must match")
        if self.distance_m[0] != 0 or np.any(np.diff(self.distance_m) <= 0):
            raise ValueError("Distance must start at zero and strictly increase")
