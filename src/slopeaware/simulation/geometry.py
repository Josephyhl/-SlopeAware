import numpy as np

from slopeaware.simulation.roads import generate_road
from slopeaware.terrain.geometry import RoadGeometry

ARCS = {
    "gentle_curve": (150, 60),
    "sharp_curve": (30, 90),
    "s_curve": (60, 70),
    "hairpin_turn": (25, 180),
}
GEOMETRY_TYPES = ("straight", *ARCS, "winding_road", "mixed_mountain_road")


def generate_geometry(
    road_type: str,
    *,
    road_length_m: float = 400,
    sampling_interval_m: float = 2,
    initial_heading_deg: float = 0,
    turn_radius_m: float | None = None,
    turn_angle_deg: float | None = None,
    turn_direction: str = "left",
    random_seed: int = 42,
    extra_samples_m: tuple[float, ...] = (),
) -> RoadGeometry:
    """Start at (0,0), heading counterclockwise from +x. Left curvature is positive.

    Center arcs between equal tangents. S-curves use the specified angle per bend.
    Sampling interval is a maximum spacing, with extra points to resolve tight arcs.
    """
    if road_type not in GEOMETRY_TYPES or turn_direction not in ("left", "right"):
        raise ValueError("Unknown road type or direction")
    if (
        not np.isfinite([road_length_m, sampling_interval_m, initial_heading_deg]).all()
        or min(road_length_m, sampling_interval_m) <= 0
    ):
        raise ValueError("Expected finite heading and positive length and spacing")
    if road_type not in ARCS and (turn_radius_m is not None or turn_angle_deg is not None):
        raise ValueError("Radius and angle apply only to circular bends")
    sign = 1 if turn_direction == "left" else -1
    if road_type in ARCS:
        radius, angle = ARCS[road_type]
        if turn_radius_m is not None:
            radius = turn_radius_m
        if turn_angle_deg is not None:
            angle = turn_angle_deg
        if not np.isfinite(radius) or radius <= 0 or not 0 < angle <= 360:
            raise ValueError("Expected positive radius and angle in (0,360]")
        length = radius * np.deg2rad(angle)
        bends = 2 if road_type == "s_curve" else 1
        tangent = (road_length_m - bends * length) / 2
        if tangent < -1e-12 * road_length_m:
            raise ValueError("Bends do not fit the requested road")
        tangent = max(0, tangent)
        pieces = [(tangent, 0), (length, sign / radius)]
        if bends == 2:
            pieces.append((length, -sign / radius))
        pieces.append((tangent, 0))
    else:
        pieces = [(road_length_m, 0)]

    extra = np.asarray(extra_samples_m, dtype=float)
    if extra.ndim != 1 or not np.all(np.isfinite(extra) & (extra >= 0) & (extra <= road_length_m)):
        raise ValueError("Extra samples must lie on the road")
    if road_type in ("winding_road", "mixed_mountain_road"):
        sampling_interval_m = min(sampling_interval_m, 5)
    grids, curvatures = [], []
    start = 0
    for length, k in pieces:
        if length <= 1e-12 * road_length_m:
            continue
        count = max(
            1, int(np.ceil(length / sampling_interval_m)), int(np.ceil(abs(k) * length / 0.4))
        )
        grid = np.linspace(start, start + length, count, endpoint=False)
        grid = np.union1d(grid, extra[(extra > start) & (extra < start + length)])
        grids.append(grid)
        curvatures.append(np.full(grid.size, k, dtype=float))
        start += length
    d = np.concatenate([*grids, [road_length_m]])
    ds = np.diff(d)
    curvature = np.concatenate(curvatures)
    if road_type in ("winding_road", "mixed_mountain_road"):
        rng = np.random.default_rng(random_seed)
        scale = 0.025 if road_type == "winding_road" else 0.055
        anchors = np.linspace(0, road_length_m, max(3, int(np.ceil(road_length_m / 40)) + 1))
        targets = rng.uniform(-scale, scale, len(anchors))
        curvature = sign * np.interp(d[:-1] + ds / 2, anchors, targets)

    # Exact circular displacement on each constant-curvature step, including k=0.
    delta = ds * curvature
    heading = np.deg2rad(initial_heading_deg % 360) + np.r_[0, np.cumsum(delta[:-1])]
    chord = ds * np.sinc(delta / (2 * np.pi))
    offset = chord * np.exp(1j * (heading + delta / 2))
    xy = np.r_[0, np.cumsum(offset)]
    return RoadGeometry(d, xy.real, xy.imag)


def geometry_experiments():
    settings = dict(road_length_m=200, sampling_interval_m=1)
    straight = generate_geometry("straight", **settings)
    curve = generate_geometry(
        "sharp_curve",
        turn_radius_m=30,
        turn_angle_deg=90,
        extra_samples_m=(20, 50, 85, 115),
        **settings,
    )
    settings["sampling_interval_m"] = 200
    uphill = generate_road("constant_uphill", grade_pct=10, **settings)

    def climb(start):
        return generate_road(
            "custom", segments=[(start, 0), (30, 15), (170 - start, 0)], **settings
        )

    return {
        "A": (straight, uphill),
        "B": (curve, uphill),
        "C": (curve, generate_road("flat", **settings)),
        "D": (curve, climb(85)),
        "E": (curve, climb(20)),
    }
