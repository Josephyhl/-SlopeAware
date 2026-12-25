import json

import numpy as np
import pandas as pd
from shapely.geometry import LineString

from slopeaware.friction.parameters import REGISTRY
from slopeaware.roads.attributes import RoadAttributes, RoadInterval, SurfaceProfile
from slopeaware.roads.features import forward_grade
from slopeaware.roads.maintenance import MaintenanceObservation, MaintenancePolicy
from slopeaware.simulation.geometry import ARCS, generate_geometry
from slopeaware.simulation.roads import generate_road
from slopeaware.simulation.weather import SCENARIOS, START, PrecipitationEvent, generate_weather
from slopeaware.terrain.curvature import aligned_intervals, sharp_mask
from slopeaware.terrain.features import steep_mask
from slopeaware.weather.profile import VARIABLES

from .configuration import digest
from .splitting import assignments

COLD = (
    "light_snowfall",
    "heavy_snowfall",
    "intermittent_snowfall",
    "prolonged_snowfall",
    "windy_snowstorm",
)
SUPPORTED = {p.material.value for p in REGISTRY}
APPROACH = {"asphalt_dirt", "asphalt_gravel"}


def seed(base, road, stream, index=0):
    return int(np.random.SeedSequence([base, road, stream, index]).generate_state(1)[0])


def choose(weights, rng, allowed=None):
    keys = [k for k in weights if allowed is None or k in allowed]
    if not keys:
        raise ValueError("Empty conditional distribution")
    weights = np.array([weights[k] for k in keys], float)
    return str(rng.choice(keys, p=weights / weights.sum()))


def strata(weights, n, rng):
    counts = np.array(list(weights.values())) * n / sum(weights.values())
    whole = np.floor(counts).astype(int)
    whole[np.argsort(whole - counts)[: n - whole.sum()]] += 1
    return rng.permutation(np.repeat(list(weights), whole)).tolist()


def build_road(cfg, i, vertical, horizontal, used=()):
    geo_seed = seed(cfg["seed"], i, 1)
    elevation_seed = seed(cfg["seed"], i, 2)
    rng = np.random.default_rng(geo_seed)
    heights = np.random.default_rng(elevation_seed)
    rejects = []
    for attempt in range(100):
        length = round(rng.uniform(*cfg["length_m"]), 3)
        args = dict(road_length_m=length, sampling_interval_m=cfg["spacing_m"])
        low, high = cfg["grade_magnitude_pct"]
        grade = heights.uniform(low, high)
        if vertical.endswith("climb"):
            grade = heights.uniform(min(high, max(10, low)), high)
        profile = generate_road(
            vertical,
            **args,
            grade_pct=None if vertical in ("flat", "mixed_mountain_road") else grade,
            random_seed=elevation_seed,
            minimum_grade_pct=-high,
            maximum_grade_pct=high,
        )
        radius = None
        if horizontal in ARCS:
            a, b = cfg["radius_m"]
            if horizontal in ("sharp_curve", "hairpin_turn"):
                b = max(a, min(b, 50))
            elif horizontal == "gentle_curve":
                a = min(b, max(a, 80))
            radius = rng.uniform(a, b)
        try:
            geometry = generate_geometry(
                horizontal,
                **args,
                turn_radius_m=radius,
                turn_direction=str(rng.choice(["left", "right"])),
                random_seed=seed(geo_seed, attempt, 1),
            )
            if not LineString(np.column_stack([geometry.x_m, geometry.y_m])).is_simple:
                raise ValueError("self intersection")
        except ValueError as exc:
            rejects.append(str(exc))
            continue
        lo, hi = cfg["stop_count"]
        count = int(rng.integers(lo, hi + 1))
        stops = tuple(sorted(rng.uniform(1, length - 1, count).round(4).tolist()))
        fingerprint = digest(
            [a.round(8).tolist() for a in (geometry.distance_m, geometry.x_m, geometry.y_m)]
        )
        if fingerprint in used:
            rejects.append("duplicate base geometry")
            continue
        fields = dict(
            length_m=length,
            geometry_hash=fingerprint,
            geometry_id="g" + fingerprint[:20],
            geometry_seed=geo_seed,
            elevation_seed=elevation_seed,
            elevation_family=vertical,
            geometry_family=horizontal,
            stop_positions=json.dumps(stops),
            rejection_count=attempt,
            rejections=json.dumps(rejects),
        )
        return fields, (geometry, profile, stops)
    raise ValueError(f"Could not fit geometry for road {i}: {rejects[-1]}")


def _allocate(cfg, ids, splits):
    n = cfg["roads"]
    base = cfg["seed"]
    w = cfg["weights"]
    regular = {k: v for k, v in w["material"].items() if k in SUPPORTED | APPROACH}
    stress = {k: v for k, v in w["material"].items() if k not in regular}
    stress["asphalt"] = 2
    if "training_design" in cfg:
        labels, vertical, horizontal = [None] * n, [None] * n, [None] * n
        materials = {}
        for code, split in enumerate(("train", "validation", "test")):
            indices = [i for i, r in enumerate(ids) if splits[r] == split]
            design = cfg["training_design"] if split == "train" else w["design"]
            for stream, (target, weights) in enumerate(
                ((labels, design), (vertical, w["elevation"]), (horizontal, w["geometry"]))
            ):
                values = strata(
                    weights, len(indices), np.random.default_rng(seed(base, code, 20 + stream))
                )
                for i, value in zip(indices, values, strict=True):
                    target[i] = value
            for j, group in enumerate(("diverse", "challenge", "stress", "boundary", "spatial")):
                members = [i for i in indices if labels[i] == group]
                if not members:
                    continue
                weights = {
                    "stress": stress,
                    "boundary": cfg["boundary"]["material"],
                    "spatial": cfg.get("spatial", {}).get("material"),
                }.get(group, regular)
                values = strata(
                    weights, len(members), np.random.default_rng(seed(base, code, 30 + j))
                )
                materials.update(zip(members, values, strict=True))
        focus = [i for i in range(n) if labels[i] == "boundary"]
        for stream, (target, weights) in enumerate(
            (
                (
                    vertical,
                    {
                        "constant_uphill": 3,
                        "constant_downhill": 3,
                        "rolling_hills": 2,
                        "short_steep_climb": 2,
                    },
                ),
                (horizontal, {"sharp_curve": 2, "s_curve": 2, "hairpin_turn": 1}),
            )
        ):
            for i, v in zip(
                focus,
                strata(weights, len(focus), np.random.default_rng(seed(base, 0, 40 + stream))),
                strict=True,
            ):
                target[i] = v
    else:
        rng = np.random.default_rng(seed(base, 0, 0))
        labels = strata(w["design"], n, rng)
        vertical = strata(w["elevation"], n, rng)
        horizontal = strata(w["geometry"], n, rng)
        materials = {
            k: strata(weights, labels.count(k), np.random.default_rng(seed(base, idx, 3)))
            for idx, (k, weights) in enumerate(
                (
                    ("stress", stress),
                    ("challenge", regular),
                    ("diverse", regular),
                    ("spatial", cfg.get("spatial", {}).get("material")),
                )
            )
            if labels.count(k)
        }
        materials = {i: materials[group].pop() for i, group in enumerate(labels)}
    return labels, vertical, horizontal, materials


def make_plan(cfg):
    n = cfg["roads"]
    base = cfg["seed"]
    w = cfg["weights"]
    ids = [f"{cfg['name']}-r{i:06d}" for i in range(n)]
    splits = assignments(ids, cfg["fractions"], base)
    labels, vertical, horizontal, materials = _allocate(cfg, ids, splits)
    rows = []
    roads = {}
    geometries = set()
    used_seeds = set()
    end = START + pd.Timedelta(hours=cfg["history_hours"])
    for i, rid in enumerate(ids):
        group = labels[i]
        material = materials[i]
        road_cfg = cfg
        if group == "boundary":
            controls = cfg["boundary"]
            road_cfg = cfg | controls
            speeds = [
                k
                for k in w["speed"]
                if controls["speed_kmh"][0] <= int(k) <= controls["speed_kmh"][1]
            ]
            order = np.random.default_rng(seed(base, i, 50))
            speed_plan = strata({k: w["speed"][k] for k in speeds}, cfg["per_road"], order)
            samples = {}
            for key in ("temperature_c", "snowfall_cm", "plow_age_h"):
                low, high = controls[key]
                size = cfg["per_road"]
                samples[key] = (
                    low + (high - low) * (order.permutation(size) + order.random(size)) / size
                )
        fields, roads[rid] = build_road(road_cfg, i, vertical[i], horizontal[i], geometries)
        geometries.add(fields["geometry_hash"])
        material_seed = seed(base, i, 3)
        mrng = np.random.default_rng(material_seed)
        width = round(mrng.uniform(4, 8), 2)
        boundary = (
            round(fields["length_m"] * mrng.uniform(0.65, 0.93), 3) if material in APPROACH else 0.0
        )
        for j in range(cfg["per_road"]):
            weather_seed, maintenance_seed, vehicle_seed, mc_seed = [
                seed(base, i, k, j) for k in range(4, 8)
            ]
            # Resolve rare finite-width seed collisions before generating any history or trial.
            while ("weather", weather_seed) in used_seeds:
                weather_seed += 2**32
            while ("trial", mc_seed) in used_seeds:
                mc_seed += 2**32
            used_seeds.update({("weather", weather_seed), ("trial", mc_seed)})
            wrng = np.random.default_rng(weather_seed)
            vrng = np.random.default_rng(vehicle_seed)
            arng = np.random.default_rng(maintenance_seed)
            allowed = set(w["weather"])
            if group == "boundary":
                allowed &= set(COLD)
            if group == "spatial":
                allowed &= set(cfg["spatial"]["weather"])
            if group != "stress":
                allowed.discard("partially_unknown_weather")
                if group == "challenge" or (material != "asphalt" and group != "spatial"):
                    allowed &= set(COLD)
            family = choose(w["weather"], wrng, allowed)
            if group == "stress" and j == 0 and "partially_unknown_weather" in allowed:
                family = "partially_unknown_weather"
            maintenance = choose(
                w["maintenance"],
                arng,
                None if group == "stress" else set(w["maintenance"]) - {"unknown"},
            )
            if group == "stress" and j == 1:
                maintenance = "unknown"
            kind = choose(w["vehicle"], vrng)
            drive = choose(w["drive"], vrng)
            transmission = choose(w["transmission"], vrng)
            speed = int(
                choose(
                    w["speed"],
                    vrng,
                    {str(x) for x in (25, 30, 35, 40)} if group == "challenge" else None,
                )
            )
            tire = choose(
                w["tire"],
                vrng,
                None if material == "asphalt" or group == "stress" else set(w["tire"]) - {"summer"},
            )
            device = "none"
            if group == "stress" or (material == "asphalt" and family in COLD):
                device = choose(w["device"], vrng)
                if device != "none" and group != "stress":
                    tire = "all_season"
            if group == "stress" and j == 2:
                tire, device = "winter", "snow_chains"
            inputs = {}
            if group == "boundary":
                speed = int(speed_plan[j])
                maintenance = "scheduled"
                inputs = {key: float(values[j]) for key, values in samples.items()}
            if group == "spatial":
                inputs = patches(cfg, seed(base, i, 8, j), roads[rid], fields["length_m"])
                if inputs["patch_mechanism"] == "maintenance":
                    options = set(w["maintenance"]) - {"unknown", maintenance}
                    inputs["patch_maintenance"] = choose(w["maintenance"], arng, options)
            sid = f"{rid}-s{j:03d}"
            rows.append(
                dict(
                    scenario_id=sid,
                    road_id=rid,
                    parent_id=rid,
                    split=splits[rid],
                    design=group,
                    material=material,
                    material_seed=material_seed,
                    width_m=width,
                    transition_m=boundary,
                    weather_id=f"w-{sid}",
                    weather_family=family,
                    weather_seed=weather_seed,
                    maintenance_id=f"m-{sid}",
                    maintenance=maintenance,
                    maintenance_seed=maintenance_seed,
                    vehicle_id="-".join([kind, drive, tire, device, transmission]),
                    vehicle_seed=vehicle_seed,
                    vehicle_type=kind,
                    drivetrain=drive,
                    tire_type=tire,
                    traction_device=device,
                    transmission=transmission,
                    speed_kmh=speed,
                    simulation_seed=mc_seed,
                    analysis_time=pd.Timestamp(end).tz_convert("UTC").isoformat(),
                    **inputs,
                    **fields,
                )
            )
    return rows, roads


def patches(cfg, patch_seed, road, length):
    """Place 1-3 surface patches, anchored on a terrain feature, as scenario inputs."""
    s = cfg["spatial"]
    rng = np.random.default_rng(patch_seed)
    geometry, profile, stops = road
    d, k, g = aligned_intervals(geometry, profile, [0, length])
    mid = (d[:-1] + d[1:]) / 2
    steep = steep_mask(g, 8)
    sites = dict(
        climb=mid[steep & (g > 0)],
        descent=mid[steep & (g < 0)],
        curve=mid[sharp_mask(k, 50)],
        stop=np.array([x for x in stops if forward_grade(profile, x) >= 8]),
        anywhere=np.array([rng.uniform(0, length)]),
    )
    anchor = choose(s["anchor"], rng, {key for key, v in sites.items() if len(v)})
    coverage = rng.uniform(*s["coverage"])
    count = int(rng.integers(1, s["max_patches"] + 1))
    sizes = np.maximum(coverage * length * rng.dirichlet(np.ones(count)), 1)
    centers = [rng.choice(sites[anchor]), *rng.uniform(0, length, count - 1)]
    spans = sorted(
        (min(max(c - w / 2, 0), length - w), min(max(c - w / 2, 0), length - w) + w)
        for c, w in zip(centers, sizes, strict=True)
    )
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    merged = [[round(a, 3), round(b, 3)] for a, b in merged]
    mechanism = choose(s["mechanism"], rng)
    return dict(
        surface_patches=json.dumps(merged),
        patch_anchor=anchor,
        patch_coverage=round(sum(b - a for a, b in merged) / length, 6),
        patch_mechanism=mechanism,
        patch_shade=round(float(rng.uniform(0.05, 0.3)), 4),
        patch_water_mm=round(float(rng.uniform(0.5, 3)), 4),
    )


def spans(row):
    value = row.get("surface_patches")
    return json.loads(value) if isinstance(value, str) else []


def in_patch(row, a, b):
    return any(lo <= (a + b) / 2 < hi for lo, hi in spans(row))


def weather_history(row, cfg):
    family = row["weather_family"]
    rng = np.random.default_rng(row["weather_seed"])
    hours = cfg["history_hours"]
    baseline, _, kind, rate = SCENARIOS[family]
    cold = family in COLD
    length = int(rng.integers(2, 7))
    if family == "prolonged_snowfall":
        length = int(rng.integers(15, min(30, hours - 2)))
    if family == "intermittent_snowfall":
        length = int(rng.integers(1, 4))
    limit = hours // 2 if family in ("rain_then_freeze", "snow_then_warming") else hours
    finish = limit - int(rng.integers(1, 5))
    finish = max(finish, length + 1)
    intensity = float(rate * rng.uniform(0.65, 1.3))
    if row["design"] == "boundary":
        intensity = row["snowfall_cm"] / (length * (4 if family == "intermittent_snowfall" else 1))
    events = []
    if rate:
        count = 4 if family == "intermittent_snowfall" else 1
        for k in range(count):
            stop = round(finish * (k + 1) / count)
            events.append(PrecipitationEvent(stop - length, length, intensity, kind))
    weather = generate_weather(
        family,
        duration_hours=hours,
        random_seed=row["weather_seed"],
        events=tuple(events),
        baseline_temperature_c=row["temperature_c"]
        if row["design"] == "boundary"
        else baseline + rng.uniform(-1, 1),
        daily_temperature_amplitude_c=rng.uniform(1, 2.5) if cold else rng.uniform(3, 5),
        transition_hours=rng.uniform(1, 5),
        temperature_change_c=rng.uniform(8, 13),
        wind_speed_range=(10, 20) if family == "windy_snowstorm" else (1, rng.uniform(3, 9)),
        peak_solar_w_m2=rng.uniform(150, 550),
    )
    fingerprint = digest(
        [
            weather.timestamp.asi8.tolist(),
            weather.precipitation_type.tolist(),
            *[getattr(weather, key).tobytes().hex() for key in VARIABLES],
        ]
    )
    return weather, events, fingerprint


def surface_profile(row, stops, weather, events):
    end = weather.timestamp[-1]
    start = weather.timestamp[0]
    hours = (end - start).total_seconds() / 3600
    a = events[0].start_hour if events else hours - 8
    b = events[-1].start_hour + events[-1].duration_hours if events else hours - 2
    route_timing = row["maintenance"]

    def plan(timing):
        if timing == "scheduled":
            return [hours - row["plow_age_h"]]
        return {
            "before": [a - 1],
            "during": [(a + b) / 2],
            "after": [b + 0.5],
            "multiple": [a - 1, (a + b) / 2, b + 0.5],
            "none": [],
            "unknown": [],
        }.get(timing)

    rng = np.random.default_rng(row["maintenance_seed"])
    salt, sand = rng.random(2) < [0.25, 0.2]
    sections = []
    trace = []
    parts = row["material"].split("_") if row["material"] in APPROACH else [row["material"]]
    pieces = []
    for i, material in enumerate(parts):
        lo = row["transition_m"] if i else 0
        hi = row["length_m"] if i == len(parts) - 1 else row["transition_m"]
        edges = {lo, hi}
        for x, y in spans(row):
            edges |= {e for e in (x, y) if lo < e < hi}
        edges = sorted(edges)
        pieces += [(i, material, p, q) for p, q in zip(edges, edges[1:]) if q - p > 1e-6]
    for i, material, start_m, end_m in pieces:
        timing = route_timing
        if row.get("patch_mechanism") == "maintenance" and in_patch(row, start_m, end_m):
            timing = row["patch_maintenance"]
        private = i > 0 or material == "dirt"
        owner = "private" if private else "municipal"
        policy = MaintenancePolicy(
            not private or timing != "none", owner, "on_request" if private else "regular"
        )
        times = [] if i and timing != "unknown" else plan(timing)
        history = []
        for hour in times:
            when = start + pd.Timedelta(hours=hour)
            history.append(
                MaintenanceObservation(
                    True,
                    bool(salt),
                    bool(sand),
                    0,
                    0 if salt else None,
                    0 if sand else None,
                    when,
                    "synthetic",
                )
            )
        age = hours - times[-1] if times else None
        recent = age is not None and age <= 24
        obs = MaintenanceObservation(
            recent,
            bool(recent and salt),
            bool(recent and sand),
            age,
            age if salt else None,
            age if sand else None,
            end,
            "synthetic",
        )
        if timing == "unknown":
            obs = MaintenanceObservation()
        trace.append([x.observation_time.isoformat() for x in history])
        sections.append(
            RoadInterval(
                start_m,
                end_m,
                material,
                RoadAttributes(
                    "driveway" if private else "residential",
                    3 if private else row["width_m"],
                    1 if private else 2,
                    private,
                ),
                policy,
                obs,
                tuple(history),
            )
        )
    return SurfaceProfile(row["length_m"], tuple(sections), stops), json.dumps(trace)
