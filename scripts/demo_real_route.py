"""Fetch a real OSRM driving route and export GeoJSON, a resampled CSV and a Folium map.

Uses the public Nominatim and OSRM servers by default (at most one request per second,
cached locally). Their usage policies: https://operations.osmfoundation.org/policies/nominatim/
and https://routing.openstreetmap.de/about.html. Routes and map data © OpenStreetMap
contributors (ODbL).
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from slopeaware.maps import GeoClient, GeoServiceError, Route
from slopeaware.maps.client import NOMINATIM_URL, OSRM_URL
from slopeaware.maps.route import destination_problems
from slopeaware.maps.webmap import route_map

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGIN = "51 Main Street, Stowe, Vermont"
DEFAULT_ORIGIN_LABEL = "Stowe Visitor Information Center, 51 Main Street, Stowe, VT"
# Centroid of the surface parking lot beside Mansfield Base Lodge, OSM way 1241791965.
DEFAULT_DESTINATION = "44.530203,-72.785668"
DEFAULT_DESTINATION_LABEL = "Stowe Mountain Resort, Mansfield Base Area parking"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--origin", default=DEFAULT_ORIGIN, help="address or 'lat,lon'")
    p.add_argument("--destination", default=DEFAULT_DESTINATION, help="address or 'lat,lon'")
    p.add_argument("--origin-label")
    p.add_argument("--destination-label")
    p.add_argument("--name", default="stowe_route", help="output file stem")
    p.add_argument("--spacing", type=float, default=5.0, help="resampling spacing in metres")
    p.add_argument("--country", default="us", help="Nominatim country filter, '' for none")
    p.add_argument("--no-alternatives", action="store_true")
    p.add_argument("--basemap", choices=("minimal", "osm"), default="minimal")
    p.add_argument("--sampled-markers", action="store_true", help="add a sampled-point layer")
    p.add_argument("--max-snap", type=float, default=150.0, help="max destination snap in m")
    p.add_argument("--nominatim-url", default=NOMINATIM_URL)
    p.add_argument("--osrm-url", default=OSRM_URL)
    p.add_argument("--user-agent", default=GeoClient.user_agent)
    p.add_argument("--timeout", type=float, default=20.0)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/raw/api_cache")
    p.add_argument("--no-cache", action="store_true")
    return p.parse_args(argv)


def label(place, text, default_text, default_label):
    if text:
        return replace(place, label=text)
    if place.source == "coordinates" and place.query == default_text and default_label:
        return replace(place, label=default_label)
    return place


def main(argv=None):
    args = parse_args(argv)
    client = GeoClient(
        nominatim_url=args.nominatim_url,
        osrm_url=args.osrm_url,
        user_agent=args.user_agent,
        timeout_s=args.timeout,
        cache_dir=None if args.no_cache else args.cache_dir,
    )
    try:
        origin = client.resolve(args.origin, countrycodes=args.country or None)
        destination = client.resolve(args.destination, countrycodes=args.country or None)
        origin = label(origin, args.origin_label, DEFAULT_ORIGIN, None)
        if args.origin == DEFAULT_ORIGIN and not args.origin_label:
            origin = replace(origin, label=f"{DEFAULT_ORIGIN_LABEL} ({origin.label})")
        destination = label(
            destination, args.destination_label, DEFAULT_DESTINATION, DEFAULT_DESTINATION_LABEL
        )
        body = client.route(origin, destination, alternatives=not args.no_alternatives)
    except (GeoServiceError, ValueError) as error:
        sys.exit(f"error: {error}")

    source = {
        "router": "OSRM",
        "osrm_url": args.osrm_url,
        "profile": client.profile,
        "geocoder": "Nominatim" if "nominatim" in (origin.source, destination.source) else None,
        "data_license": "© OpenStreetMap contributors, ODbL 1.0",
        "osrm_data_version": body.get("data_version"),
    }
    route, *alternatives = Route.all_from_osrm(body, origin, destination, source)
    problems = destination_problems(route, args.max_snap)
    if problems:
        sys.exit("error: destination is not an accessible driving location: " + "; ".join(problems))

    sampled = route.resample(args.spacing)
    geometry = route.road_geometry(args.spacing)
    raw = ROOT / "data/raw" / f"{args.name}.geojson"
    csv = ROOT / "data/processed" / f"{args.name}.csv"
    html = ROOT / "outputs" / f"{args.name}.html"
    route.write_geojson(raw, alternatives)
    csv.parent.mkdir(parents=True, exist_ok=True)
    frame = sampled.frame(route.snapped_origin)
    frame["road_distance_m"] = geometry.distance_m
    frame.to_csv(csv, index_label="index", float_format="%.8f")
    html.parent.mkdir(parents=True, exist_ok=True)
    route_map(
        route,
        alternatives,
        sampled=sampled if args.sampled_markers else None,
        basemap=args.basemap,
    ).save(html)

    report = {
        **route.summary(),
        "origin_source": origin.source,
        "destination_source": destination.source,
        "alternatives": [
            {"osrm_distance_m": a.osrm_distance_m, "osrm_duration_s": a.osrm_duration_s}
            for a in alternatives
        ],
        "resample_spacing_m": args.spacing,
        "resampled_point_count": len(sampled),
        "road_geometry_length_m": float(geometry.distance_m[-1]),
        "api_requests": client.stats["requests"],
        "cache_hits": client.stats["cache_hits"],
        "request_log": client.log,
        "outputs": [str(p.relative_to(ROOT)) for p in (raw, csv, html)],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
