"""Real driving routes as ordered WGS84 polylines with independent geodesic distances."""

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pyproj import Transformer

from ..terrain.geometry import RoadGeometry
from .client import GEOD, LatLon, Place


def segment_lengths(lat, lon):
    return GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2]


def cumulative_distance(lat, lon):
    return np.concatenate(([0.0], np.cumsum(segment_lengths(lat, lon))))


def drop_repeats(lat, lon):
    keep = np.concatenate(([True], (np.diff(lat) != 0) | (np.diff(lon) != 0)))
    return lat[keep], lon[keep]


@dataclass(frozen=True, eq=False)
class RoutePoints:
    """Ordered points along a route; distance_m is cumulative geodesic distance."""

    lat: NDArray[np.float64]
    lon: NDArray[np.float64]
    distance_m: NDArray[np.float64]

    def __post_init__(self):
        n = len(self.lat)
        if n < 2 or len(self.lon) != n or len(self.distance_m) != n:
            raise ValueError("Route needs at least two matching lat/lon/distance values")
        for name in ("lat", "lon", "distance_m"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if np.abs(self.lat).max() > 90 or np.abs(self.lon).max() > 180:
            raise ValueError("Coordinates out of range; arrays must be lat and lon in degrees")

    @classmethod
    def from_latlon(cls, lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        if lat.size and (np.abs(lat).max() > 90 or np.abs(lon).max() > 180):
            raise ValueError("Coordinates out of range; arrays must be lat and lon in degrees")
        return cls(lat, lon, cumulative_distance(lat, lon))

    def __len__(self):
        return len(self.lat)

    @property
    def length_m(self):
        return float(self.distance_m[-1])

    def resample(self, spacing_m=5.0):
        """Points every spacing_m along the geodesic polyline, plus the final point."""
        if not spacing_m > 0:
            raise ValueError("spacing_m must be positive")
        lat, lon = drop_repeats(self.lat, self.lon)
        if len(lat) < 2:
            raise ValueError("Route has no length")
        az, _, seg = GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        targets = np.arange(0.0, cum[-1], spacing_m)
        if cum[-1] - targets[-1] < 1e-6 * spacing_m:
            targets = targets[:-1]
        i = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
        out_lon, out_lat, _ = GEOD.fwd(lon[i], lat[i], az[i], targets - cum[i])
        return RoutePoints(
            np.append(out_lat, lat[-1]), np.append(out_lon, lon[-1]), np.append(targets, cum[-1])
        )

    def local_xy(self, origin=None):
        """East/north metres on an azimuthal equidistant projection centred on origin."""
        origin = origin or LatLon(self.lat[0], self.lon[0])
        proj = Transformer.from_crs(
            "EPSG:4326",
            f"+proj=aeqd +lat_0={origin.lat} +lon_0={origin.lon} +datum=WGS84 +units=m",
            always_xy=True,
        )
        return proj.transform(self.lon, self.lat)

    def frame(self, origin=None):
        x, y = self.local_xy(origin)
        return pd.DataFrame(
            {"lat": self.lat, "lon": self.lon, "distance_m": self.distance_m, "x_m": x, "y_m": y}
        )


@dataclass(frozen=True, eq=False)
class Route:
    """An OSRM driving route. `points` is OSRM's full geometry, kept unmodified."""

    origin: Place
    destination: Place
    snapped_origin: LatLon
    snapped_destination: LatLon
    osrm_snap_m: tuple[float, float]
    snapped_names: tuple[str, str]
    points: RoutePoints
    osrm_distance_m: float
    osrm_duration_s: float
    source: dict = field(default_factory=dict)

    @classmethod
    def from_osrm(cls, body, origin, destination, index=0, source=None):
        try:
            data = body["routes"][index]
            start, end = body["waypoints"]
            coords = np.asarray(data["geometry"]["coordinates"], dtype=float)
            if coords.ndim != 2 or coords.shape[1] != 2:
                raise ValueError("geometry must be [lon, lat] pairs")
            return cls(
                origin=origin,
                destination=destination,
                snapped_origin=LatLon.from_lonlat(start["location"]),
                snapped_destination=LatLon.from_lonlat(end["location"]),
                osrm_snap_m=tuple(float(w.get("distance", "nan")) for w in (start, end)),
                snapped_names=(start.get("name", ""), end.get("name", "")),
                # GeoJSON stores [lon, lat].
                points=RoutePoints.from_latlon(coords[:, 1], coords[:, 0]),
                osrm_distance_m=float(data["distance"]),
                osrm_duration_s=float(data["duration"]),
                source={**(source or {}), "route_index": index},
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid OSRM route: {error}") from error

    @classmethod
    def all_from_osrm(cls, body, origin, destination, source=None):
        return [
            cls.from_osrm(body, origin, destination, i, source) for i in range(len(body["routes"]))
        ]

    @property
    def geodesic_length_m(self):
        return self.points.length_m

    @property
    def distance_difference_pct(self):
        return 100 * (self.geodesic_length_m - self.osrm_distance_m) / self.osrm_distance_m

    @property
    def snap_m(self):
        """Geodesic distance from each requested point to where OSRM snapped it."""
        return (
            self.origin.distance_to(self.snapped_origin),
            self.destination.distance_to(self.snapped_destination),
        )

    def resample(self, spacing_m=5.0):
        return self.points.resample(spacing_m)

    def road_geometry(self, spacing_m=5.0, origin=None):
        """RoadGeometry in local metres centred on origin (default: the snapped start).

        Distance follows the full route geometry, so chords between samples may be shorter at
        bends. The projection stretches chords by under 1 ppm within ~15 km of the centre;
        those steps take the chord length so RoadGeometry's chord check still holds.
        """
        points = self.resample(spacing_m)
        x, y = (np.asarray(v) for v in points.local_xy(origin or self.snapped_origin))
        steps = np.maximum(np.diff(points.distance_m), np.hypot(np.diff(x), np.diff(y)))
        return RoadGeometry(np.concatenate(([0.0], np.cumsum(steps))), x, y)

    def summary(self):
        return {
            "origin_requested": [self.origin.lat, self.origin.lon],
            "origin_label": self.origin.label,
            "destination_requested": [self.destination.lat, self.destination.lon],
            "destination_label": self.destination.label,
            "origin_snapped": [self.snapped_origin.lat, self.snapped_origin.lon],
            "destination_snapped": [self.snapped_destination.lat, self.snapped_destination.lon],
            "snapped_road_names": list(self.snapped_names),
            "osrm_snap_distance_m": list(self.osrm_snap_m),
            "geodesic_snap_distance_m": list(self.snap_m),
            "osrm_distance_m": self.osrm_distance_m,
            "osrm_duration_s": self.osrm_duration_s,
            "geodesic_distance_m": self.geodesic_length_m,
            "distance_difference_pct": self.distance_difference_pct,
            "point_count": len(self.points),
            **self.source,
        }

    def geojson(self, alternatives=()):
        def point(p, role):
            return {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [p.lon, p.lat]},
                "properties": {"role": role, "label": getattr(p, "label", "")},
            }

        def line(route, role):
            return {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": np.column_stack((route.points.lon, route.points.lat)).tolist(),
                },
                "properties": {"role": role, **route.summary()},
            }

        features = [line(self, "route")]
        features += [line(r, f"alternative_{i}") for i, r in enumerate(alternatives, 1)]
        features += [
            point(self.origin, "origin_requested"),
            point(self.snapped_origin, "origin_snapped"),
            point(self.destination, "destination_requested"),
            point(self.snapped_destination, "destination_snapped"),
        ]
        return {"type": "FeatureCollection", "features": features}

    def write_geojson(self, path, alternatives=()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.geojson(alternatives), indent=1))


NOT_DRIVABLE = {("natural", "peak"), ("natural", "saddle"), ("natural", "ridge")}
NOT_DRIVABLE_CATEGORIES = {"aerialway", "piste"}


def destination_problems(route, max_snap_m=150.0):
    """Reasons the destination may not be a drivable place, such as a summit or ski trail."""
    problems = []
    place = route.destination
    if (place.category, place.kind) in NOT_DRIVABLE or place.category in NOT_DRIVABLE_CATEGORIES:
        problems.append(f"destination is tagged {place.category}={place.kind}")
    snap = route.snap_m[1]
    if snap > max_snap_m:
        problems.append(f"nearest drivable road is {snap:.0f} m from the destination")
    return problems
