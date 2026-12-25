"""Nominatim geocoding and OSRM routing with rate limiting and a local response cache.

The public servers are shared community resources. Their policies allow at most one request
per second, require an identifying User-Agent, require client-side caching and forbid bulk or
autocomplete use: https://operations.osmfoundation.org/policies/nominatim/ and
https://routing.openstreetmap.de/about.html. Point the endpoints at your own instances for
anything heavier than occasional interactive use.
"""

import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import requests
from pyproj import Geod

GEOD = Geod(ellps="WGS84")
DEFAULT_USER_AGENT = "SlopeAware/0.1 (winter road accessibility research prototype)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org"
OSRM_URL = "https://router.project-osrm.org"
_COORDS = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*[,;\s]\s*([-+]?\d+(?:\.\d+)?)\s*$")


class GeoServiceError(RuntimeError):
    pass


class LocationNotFoundError(GeoServiceError):
    pass


class AmbiguousLocationError(GeoServiceError):
    def __init__(self, query, candidates):
        self.candidates = candidates
        lines = "\n".join(f"  {c.lat:.6f},{c.lon:.6f}  {c.label}" for c in candidates)
        super().__init__(f"{query!r} matches places far apart; pass coordinates:\n{lines}")


class RouteNotFoundError(GeoServiceError):
    pass


@dataclass(frozen=True)
class LatLon:
    lat: float
    lon: float

    def __post_init__(self):
        lat, lon = float(self.lat), float(self.lon)
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise ValueError("Coordinates must be finite")
        if not -90 <= lat <= 90:
            raise ValueError(f"Latitude {lat} outside [-90, 90]; coordinates are lat,lon")
        if not -180 <= lon <= 180:
            raise ValueError(f"Longitude {lon} outside [-180, 180]")
        object.__setattr__(self, "lat", lat)
        object.__setattr__(self, "lon", lon)

    @classmethod
    def from_lonlat(cls, pair):
        lon, lat = pair
        return cls(lat, lon)

    def osrm(self):
        return f"{self.lon:.7f},{self.lat:.7f}"

    def distance_to(self, other):
        return GEOD.inv(self.lon, self.lat, other.lon, other.lat)[2]


@dataclass(frozen=True)
class Place(LatLon):
    label: str = ""
    query: str = ""
    source: str = "coordinates"
    category: str = ""
    kind: str = ""
    osm: str = ""


def parse_coordinates(text):
    """Return a Place for 'lat,lon' text, or None if the text is not a coordinate pair."""
    match = _COORDS.match(text)
    if not match:
        return None
    return Place(float(match[1]), float(match[2]), label=text.strip(), query=text)


@dataclass
class GeoClient:
    nominatim_url: str = NOMINATIM_URL
    osrm_url: str = OSRM_URL
    profile: str = "driving"
    user_agent: str = DEFAULT_USER_AGENT
    timeout_s: float = 20.0
    min_interval_s: float = 1.0
    cache_dir: Path | None = None
    cache_max_age_s: float | None = 30 * 86400
    ambiguity_m: float = 1000.0
    session: requests.Session = field(default_factory=requests.Session)
    clock: object = time.monotonic
    sleep: object = time.sleep
    stats: Counter = field(default_factory=Counter)
    log: list = field(default_factory=list)

    def __post_init__(self):
        if self.min_interval_s < 1 and any(
            host in url
            for host in ("openstreetmap.org", "project-osrm.org", "openstreetmap.de")
            for url in (self.nominatim_url, self.osrm_url)
        ):
            raise ValueError("Public OSM services allow at most one request per second")
        self._last = {}

    def _cache_path(self, url, params):
        if self.cache_dir is None:
            return None
        key = json.dumps([url, sorted(params.items())], separators=(",", ":"))
        return Path(self.cache_dir) / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"

    def get_json(self, url, params=None):
        params = dict(params or {})
        path = self._cache_path(url, params)
        if path is not None and path.exists():
            age = time.time() - path.stat().st_mtime
            if self.cache_max_age_s is None or age <= self.cache_max_age_s:
                self.stats["cache_hits"] += 1
                self.log.append(("cache", url))
                return json.loads(path.read_text())["body"]

        host = urlsplit(url).netloc
        wait = self._last.get(host, -math.inf) + self.min_interval_s - self.clock()
        if wait > 0:
            self.sleep(wait)
        self.stats["requests"] += 1
        self.log.append(("network", url))
        try:
            response = self.session.get(
                url,
                params=params,
                timeout=self.timeout_s,
                headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            )
        except requests.RequestException as error:
            raise GeoServiceError(f"Request to {host} failed: {error}") from error
        finally:
            self._last[host] = self.clock()
        try:
            body = response.json()
        except ValueError:
            body = None
        # OSRM answers 400 with a JSON code such as NoRoute or InvalidQuery.
        if response.status_code != 200 and not (isinstance(body, dict) and "code" in body):
            raise GeoServiceError(f"{host} returned HTTP {response.status_code}")
        if body is None:
            raise GeoServiceError(f"{host} returned a response that is not JSON")
        if path is not None and response.status_code == 200:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"url": url, "params": params, "body": body}))
        return body

    def geocode(self, query, limit=5, countrycodes=None):
        params = {"q": query, "format": "jsonv2", "limit": limit}
        if countrycodes:
            params["countrycodes"] = countrycodes
        body = self.get_json(f"{self.nominatim_url.rstrip('/')}/search", params)
        if not isinstance(body, list):
            raise GeoServiceError("Nominatim returned an unexpected response")
        places = []
        for item in body:
            try:
                places.append(
                    Place(
                        float(item["lat"]),
                        float(item["lon"]),
                        label=item.get("display_name", ""),
                        query=query,
                        source="nominatim",
                        category=item.get("category") or item.get("class", ""),
                        kind=item.get("type", ""),
                        osm=f"{item.get('osm_type', '')}/{item.get('osm_id', '')}",
                    )
                )
            except (KeyError, TypeError, ValueError) as error:
                raise GeoServiceError(f"Nominatim returned an invalid place: {error}") from error
        return places

    def resolve(self, text, countrycodes=None):
        """Accept 'lat,lon' coordinates or an address; addresses must resolve unambiguously."""
        if isinstance(text, LatLon):
            return text
        place = parse_coordinates(text)
        if place is not None:
            return place
        if not text.strip():
            raise ValueError("Empty location")
        places = self.geocode(text, countrycodes=countrycodes)
        if not places:
            raise LocationNotFoundError(f"No match for {text!r}")
        far = [p for p in places[1:] if places[0].distance_to(p) > self.ambiguity_m]
        if far:
            raise AmbiguousLocationError(text, places)
        return places[0]

    def route(self, origin, destination, alternatives=True):
        coords = f"{origin.osrm()};{destination.osrm()}"
        url = f"{self.osrm_url.rstrip('/')}/route/v1/{self.profile}/{coords}"
        params = {
            "overview": "full",
            "geometries": "geojson",
            "alternatives": str(bool(alternatives)).lower(),
            "steps": "false",
        }
        body = self.get_json(url, params)
        code = body.get("code") if isinstance(body, dict) else None
        if code in ("NoRoute", "NoSegment"):
            raise RouteNotFoundError(f"OSRM {code}: {body.get('message', 'no route')}")
        if code != "Ok":
            raise GeoServiceError(f"OSRM {code}: {body.get('message', 'invalid response')}")
        if not body.get("routes") or len(body.get("waypoints", [])) != 2:
            raise GeoServiceError("OSRM response lacks routes or waypoints")
        return body
