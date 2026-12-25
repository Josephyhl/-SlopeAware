import json

import numpy as np
import pytest
import requests

from slopeaware.maps import (
    AmbiguousLocationError,
    GeoClient,
    GeoServiceError,
    LatLon,
    LocationNotFoundError,
    Route,
    RouteNotFoundError,
    RoutePoints,
    parse_coordinates,
)
from slopeaware.maps.client import GEOD
from slopeaware.maps.route import destination_problems
from slopeaware.maps.webmap import route_map

# A short eastward road at Stowe latitude, then a turn north.
LINE = [[-72.70, 44.46], [-72.69, 44.46], [-72.69, 44.47]]


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout, "headers": headers})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def client(*responses, **kwargs):
    clock = Clock()
    c = GeoClient(session=FakeSession(*responses), clock=clock, sleep=clock.sleep, **kwargs)
    return c, clock


def osrm_body(lines=(LINE,), snap=(3.2, 4.1)):
    routes = [
        {
            "distance": GEOD.line_length(*zip(*line)),
            "duration": 120.0,
            "geometry": {"type": "LineString", "coordinates": line},
        }
        for line in lines
    ]
    first = lines[0]
    return {
        "code": "Ok",
        "routes": routes,
        "waypoints": [
            {"location": first[0], "distance": snap[0], "name": "Main Street"},
            {"location": first[-1], "distance": snap[1], "name": ""},
        ],
    }


def place(text):
    return parse_coordinates(text)


def test_latlon_validation_and_osrm_order():
    p = LatLon(44.46, -72.69)
    assert p.osrm() == "-72.6900000,44.4600000"
    assert LatLon.from_lonlat([-72.69, 44.46]) == p
    with pytest.raises(ValueError, match="lat,lon"):
        LatLon(-172.0, 44.46)
    with pytest.raises(ValueError):
        LatLon(44.0, 200.0)
    with pytest.raises(ValueError):
        LatLon(float("nan"), 0.0)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("44.465638,-72.6863856", (44.465638, -72.6863856)),
        (" 44.5 ; -72.7 ", (44.5, -72.7)),
        ("44.5 -72.7", (44.5, -72.7)),
        ("51 Main Street, Stowe", None),
    ],
)
def test_parse_coordinates(text, expected):
    result = parse_coordinates(text)
    assert (result.lat, result.lon) == expected if expected else result is None


def test_geocode_parses_nominatim_strings_and_sends_policy_headers():
    body = [
        {
            "lat": "44.4656380",
            "lon": "-72.6863856",
            "display_name": "51, Main Street, Stowe",
            "category": "building",
            "type": "yes",
            "osm_type": "way",
            "osm_id": 1,
        }
    ]
    c, _ = client(FakeResponse(body), timeout_s=7)
    result = c.resolve("51 Main Street, Stowe", countrycodes="us")
    assert (result.lat, result.lon, result.source) == (44.465638, -72.6863856, "nominatim")
    call = c.session.calls[0]
    assert call["url"] == "https://nominatim.openstreetmap.org/search"
    assert call["params"] == {
        "q": "51 Main Street, Stowe",
        "format": "jsonv2",
        "limit": 5,
        "countrycodes": "us",
    }
    assert call["timeout"] == 7
    assert call["headers"]["User-Agent"].startswith("SlopeAware/")


def test_coordinates_skip_geocoder():
    c, _ = client()
    p = c.resolve("44.5,-72.7")
    assert (p.lat, p.lon, p.source) == (44.5, -72.7, "coordinates")
    assert c.stats["requests"] == 0


def test_ambiguous_and_missing_addresses():
    far = [
        {"lat": "44.46", "lon": "-72.69", "display_name": "Main St, Stowe VT"},
        {"lat": "41.80", "lon": "-71.40", "display_name": "Main St, Providence RI"},
    ]
    near = [far[0], {"lat": "44.4601", "lon": "-72.6901", "display_name": "same block"}]
    c, _ = client(FakeResponse(far), FakeResponse([]), FakeResponse(near))
    with pytest.raises(AmbiguousLocationError) as error:
        c.resolve("Main Street")
    assert len(error.value.candidates) == 2
    with pytest.raises(LocationNotFoundError):
        c.resolve("nowhere at all")
    assert c.resolve("Main Street, Stowe").label == "Main St, Stowe VT"
    with pytest.raises(ValueError):
        c.resolve("   ")


def test_route_request_uses_lonlat_and_full_geometry():
    c, _ = client(FakeResponse(osrm_body()))
    c.route(LatLon(44.46, -72.70), LatLon(44.47, -72.69))
    call = c.session.calls[0]
    assert call["url"].endswith("/route/v1/driving/-72.7000000,44.4600000;-72.6900000,44.4700000")
    assert call["params"]["overview"] == "full"
    assert call["params"]["geometries"] == "geojson"


@pytest.mark.parametrize(
    "response, error",
    [
        (FakeResponse({"code": "NoRoute", "message": "Impossible route"}, 400), RouteNotFoundError),
        (FakeResponse({"code": "NoSegment"}, 400), RouteNotFoundError),
        (FakeResponse({"code": "InvalidQuery"}, 400), GeoServiceError),
        (FakeResponse({"code": "Ok", "routes": []}), GeoServiceError),
        (FakeResponse(ValueError("not json")), GeoServiceError),
        (FakeResponse("<html>busy</html>", 503), GeoServiceError),
        (requests.ConnectionError("offline"), GeoServiceError),
        (requests.Timeout("slow"), GeoServiceError),
    ],
)
def test_route_errors(response, error):
    c, _ = client(response)
    with pytest.raises(error):
        c.route(LatLon(44.46, -72.70), LatLon(44.47, -72.69))


def test_invalid_nominatim_payloads():
    c, _ = client(FakeResponse({"error": "x"}), FakeResponse([{"lat": "abc", "lon": "1"}]))
    with pytest.raises(GeoServiceError):
        c.geocode("x")
    with pytest.raises(GeoServiceError):
        c.geocode("y")


def test_rate_limit_per_host():
    c, clock = client(*(FakeResponse([]) for _ in range(3)))
    for _ in range(3):
        c.geocode("x")
        clock.now += 0.25
    assert clock.slept == pytest.approx([0.75, 0.75])
    with pytest.raises(ValueError):
        GeoClient(min_interval_s=0.1)


def test_cache_hits_skip_network_and_errors_are_not_cached(tmp_path):
    c, _ = client(
        FakeResponse({"code": "NoRoute"}, 400), FakeResponse(osrm_body()), cache_dir=tmp_path
    )
    a, b = LatLon(44.46, -72.70), LatLon(44.47, -72.69)
    with pytest.raises(RouteNotFoundError):
        c.route(a, b)
    first = c.route(a, b)
    second = c.route(a, b)
    assert first == second
    assert (c.stats["requests"], c.stats["cache_hits"]) == (2, 1)
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_cache_expiry(tmp_path):
    c, _ = client(FakeResponse([]), FakeResponse([]), cache_dir=tmp_path, cache_max_age_s=-1)
    c.geocode("x")
    c.geocode("x")
    assert c.stats["requests"] == 2


def test_route_from_osrm_preserves_geometry_and_distances():
    body = osrm_body()
    origin, dest = place("44.4600,-72.7001"), place("44.4701,-72.6900")
    route = Route.from_osrm(body, origin, dest, source={"router": "OSRM"})
    np.testing.assert_array_equal(route.points.lat, [44.46, 44.46, 44.47])
    np.testing.assert_array_equal(route.points.lon, [-72.70, -72.69, -72.69])
    assert route.snapped_origin == LatLon(44.46, -72.70)
    assert route.osrm_snap_m == (3.2, 4.1)
    assert route.snapped_names == ("Main Street", "")
    # 0.01 deg of longitude at 44.46 N is about 795 m; 0.01 deg of latitude about 1111 m.
    east = GEOD.inv(-72.70, 44.46, -72.69, 44.46)[2]
    assert 790 < east < 800
    assert route.points.distance_m[1] == pytest.approx(east)
    assert route.geodesic_length_m == pytest.approx(body["routes"][0]["distance"])
    assert route.distance_difference_pct == pytest.approx(0, abs=1e-9)
    assert route.snap_m[0] == pytest.approx(origin.distance_to(LatLon(44.46, -72.70)))
    assert route.summary()["router"] == "OSRM"


def test_swapped_geojson_coordinates_are_rejected():
    body = osrm_body()
    body["routes"][0]["geometry"]["coordinates"] = [[44.46, -172.0], [44.47, -172.0]]
    with pytest.raises(ValueError, match="range"):
        Route.from_osrm(body, place("0,0"), place("0,1"))


def test_invalid_route_payload():
    with pytest.raises(ValueError):
        Route.from_osrm({"routes": [{}], "waypoints": []}, place("0,0"), place("0,1"))


def test_alternatives():
    alt = [[-72.70, 44.46], [-72.70, 44.47], [-72.69, 44.47]]
    route, other = Route.all_from_osrm(osrm_body((LINE, alt)), place("44.46,-72.7"), place("1,1"))
    assert other.source["route_index"] == 1
    assert other.points.lat[1] == 44.47


def test_resample_spacing_endpoints_and_original_kept():
    route = Route.from_osrm(osrm_body(), place("44.46,-72.70"), place("44.47,-72.69"))
    sampled = route.resample(5.0)
    assert len(route.points) == 3
    steps = np.diff(sampled.distance_m)
    assert steps[:-1] == pytest.approx(5.0)
    assert 0 < steps[-1] <= 5.0
    assert sampled.distance_m[-1] == pytest.approx(route.geodesic_length_m)
    assert (sampled.lat[0], sampled.lon[-1]) == (44.46, -72.69)
    # Samples stay on the original geodesic segments.
    corner = np.argmin(np.abs(sampled.distance_m - route.points.distance_m[1]))
    assert abs(sampled.lat[: corner - 1] - 44.46).max() < 1e-6
    assert len(route.resample(100.0)) < len(sampled)
    with pytest.raises(ValueError):
        route.resample(0)


def test_resample_ignores_repeated_vertices():
    points = RoutePoints.from_latlon([44.46, 44.46, 44.46], [-72.70, -72.70, -72.69])
    assert points.resample(50).distance_m[-1] == pytest.approx(points.length_m)
    with pytest.raises(ValueError):
        RoutePoints.from_latlon([44.0, 44.0], [-72.0, -72.0]).resample()


def test_local_xy_and_road_geometry():
    route = Route.from_osrm(osrm_body(), place("44.46,-72.70"), place("44.47,-72.69"))
    x, y = route.points.local_xy()
    assert (x[0], y[0]) == pytest.approx((0, 0), abs=1e-6)
    assert x[1] == pytest.approx(route.points.distance_m[1], rel=1e-5)
    assert abs(y[1]) < 0.1 * x[1]
    assert y[2] > y[1]
    geometry = route.road_geometry(5.0)
    assert geometry.distance_m[-1] == pytest.approx(route.geodesic_length_m, rel=1e-6)
    assert np.hypot(geometry.x_m[-1] - x[-1], geometry.y_m[-1] - y[-1]) < 1e-3


def test_destination_problems():
    route = Route.from_osrm(osrm_body(), place("44.46,-72.70"), place("44.47,-72.69"))
    assert destination_problems(route) == []
    from dataclasses import replace

    summit = replace(route.destination, category="natural", kind="peak", lat=44.50)
    problems = destination_problems(replace(route, destination=summit))
    assert len(problems) == 2


def test_geojson_and_map(tmp_path):
    alt = [[-72.70, 44.46], [-72.70, 44.47], [-72.69, 44.47]]
    route, other = Route.all_from_osrm(
        osrm_body((LINE, alt)), place("44.46,-72.70"), place("44.47,-72.69")
    )
    path = tmp_path / "r.geojson"
    route.write_geojson(path, [other])
    data = json.loads(path.read_text())
    assert data["features"][0]["geometry"]["coordinates"][0] == [-72.70, 44.46]
    roles = [f["properties"]["role"] for f in data["features"]]
    assert roles[:2] == ["route", "alternative_1"]
    html = route_map(route, [other], sampled=route.resample(50)).get_root().render()
    assert "openstreetmap.org/copyright" in html
    assert "OSRM" in html and "maplibreGL" in html
    assert "Alternative 1" in html and "1 km (geodesic)" in html
    osm = route_map(route, basemap="osm").get_root().render()
    assert "maplibreGL" not in osm and "tile.openstreetmap.org" in osm
