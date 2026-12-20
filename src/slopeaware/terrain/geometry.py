from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .profile import RoadProfile


@dataclass(frozen=True, eq=False)
class RoadGeometry:
    """Local Cartesian meters. Distance follows the road, so chords may be shorter."""

    distance_m: NDArray[np.float64]
    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]

    def __post_init__(self):
        for name in ("distance_m", "x_m", "y_m"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
                raise ValueError(f"{name} needs at least two finite values in one dimension")
            if values.size != len(self.distance_m):
                raise ValueError("Coordinate lengths must match")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        steps = np.diff(self.distance_m)
        if self.distance_m[0] != 0 or np.any(steps <= 0):
            raise ValueError("Distance must start at zero and strictly increase")
        chords = np.hypot(np.diff(self.x_m), np.diff(self.y_m))
        if np.any(chords == 0):
            raise ValueError("Duplicate consecutive coordinates")
        if np.any(chords > steps * (1 + 1e-10) + 1e-10):
            raise ValueError("Chord exceeds horizontal road distance")

    def check_length(self, profile: RoadProfile):
        if not np.isclose(self.distance_m[-1], profile.distance_m[-1], rtol=1e-12, atol=1e-10):
            raise ValueError("Geometry and elevation must cover the same road")

    def coordinates_3d(self, profile: RoadProfile) -> NDArray[np.float64]:
        """Return distance, x, y, elevation on the union grid using linear interpolation."""
        self.check_length(profile)
        d = np.union1d(self.distance_m, profile.distance_m[:-1])
        return np.column_stack(
            (
                d,
                np.interp(d, self.distance_m, self.x_m),
                np.interp(d, self.distance_m, self.y_m),
                np.interp(d, profile.distance_m, profile.elevation_m),
            )
        )
