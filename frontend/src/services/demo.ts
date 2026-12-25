import stowe from "../data/stowe_route.json";
import { cumulativeDistance } from "../lib/geo";
import type { Factor, LonLat, Place, Route, Vehicle } from "../types";
import type {
  ElevationSample,
  EstimateService,
  RoadInterval,
  RouteFeatures,
  RouteService,
  Services,
  SurfaceService,
  TerrainService,
} from "./types";

// Deterministic fixtures for everything Phase 9A did not measure. Only the route geometry,
// endpoints, distance and duration are real (OSRM + Nominatim, © OpenStreetMap contributors).

const clamp = (x: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, x));

export function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Smooth deterministic noise in [0, 1] along the route. */
function wave(seed: number, x: number): number {
  const p1 = (seed % 997) / 997;
  const p2 = (seed % 613) / 613;
  return 0.5 + 0.3 * Math.sin(2 * Math.PI * (x / 1700 + p1)) + 0.2 * Math.sin(2 * Math.PI * (x / 530 + p2));
}

type Feature = { geometry: { type: string; coordinates: unknown }; properties: Record<string, unknown> };
const features = (stowe as { features: Feature[] }).features;
const line = features.find((f) => f.properties.role === "route")!;
const props = line.properties as {
  osrm_distance_m: number;
  osrm_duration_s: number;
  geodesic_distance_m: number;
  osrm_snap_distance_m: [number, number];
  router: string;
  geocoder: string;
  data_license: string;
};
const point = (role: string) =>
  features.find((f) => f.properties.role === role)!.geometry.coordinates as LonLat;

export const DEMO_PLACES: Place[] = [
  {
    id: "stowe-visitor-center",
    name: "Stowe Visitor Information Center",
    detail: "51 Main Street, Stowe, VT",
    requested: point("origin_requested"),
    snapped: point("origin_snapped"),
    snapDistanceM: props.osrm_snap_distance_m[0],
  },
  {
    id: "mansfield-base-parking",
    name: "Mansfield Base Area parking",
    detail: "Stowe Mountain Resort, VT",
    requested: point("destination_requested"),
    snapped: point("destination_snapped"),
    snapDistanceM: props.osrm_snap_distance_m[1],
  },
];

const FORWARD = line.geometry.coordinates as LonLat[];

export class UnsupportedRouteError extends Error {}

export const demoRoutes: RouteService = {
  places: () => DEMO_PLACES,
  async getRoute(originId, destinationId) {
    const ids = DEMO_PLACES.map((p) => p.id);
    if (!ids.includes(originId) || !ids.includes(destinationId) || originId === destinationId) {
      throw new UnsupportedRouteError(
        "Demo mode only has the real route between the Stowe Visitor Center and Mansfield Base parking.",
      );
    }
    const reversed = originId !== ids[0];
    const coordinates = reversed ? [...FORWARD].reverse() : FORWARD;
    const [origin, destination] = reversed ? [DEMO_PLACES[1], DEMO_PLACES[0]] : DEMO_PLACES;
    return {
      id: `stowe${reversed ? "-reversed" : ""}`,
      origin,
      destination,
      coordinates,
      distanceAlongM: cumulativeDistance(coordinates),
      osrmDistanceM: props.osrm_distance_m,
      osrmDurationS: props.osrm_duration_s,
      geodesicDistanceM: props.geodesic_distance_m,
      reversed,
      source: {
        router: props.router,
        geocoder: props.geocoder,
        license: props.data_license,
        retrieved: "2026-12-25",
      },
    } satisfies Route;
  },
};

/** Distance from the village end, so reversed routes see the same terrain. */
const forwardM = (route: Route, d: number) => (route.reversed ? route.geodesicDistanceM - d : d);

export const demoTerrain: TerrainService = {
  async profile(route, spacingM) {
    const total = route.distanceAlongM[route.distanceAlongM.length - 1];
    const n = Math.max(2, Math.ceil(total / spacingM) + 1);
    const out: ElevationSample[] = [];
    for (let i = 0; i < n; i++) {
      const d = Math.min(total, i * spacingM);
      const u = clamp(forwardM(route, d) / route.geodesicDistanceM);
      const elevationM =
        216 +
        255 * (0.55 * u + 0.45 * u ** 2.2) +
        5 * Math.sin(2 * Math.PI * (u * 7 + 0.2)) +
        3 * Math.sin(2 * Math.PI * (u * 19 + 0.6));
      out.push({ distanceM: d, elevationM });
    }
    return out;
  },
};

export const demoSurface: SurfaceService = {
  async forecast(route, departure, profile) {
    const date = new Date(departure);
    const seed = hash(departure.slice(0, 10));
    const hour = date.getHours() + date.getMinutes() / 60;
    const r = (k: number) => ((seed >>> k) % 1000) / 1000;
    const airTemperatureC = -11 + 12 * r(0) + 4 * Math.sin((2 * Math.PI * (hour - 9)) / 24);
    const snowDepthCm = Math.round(3 + 22 * r(3));
    const snowfallLast6hCm = Math.round(6 * r(7) ** 2 * 10) / 10;
    const plowStartH = 1 + 6 * r(11);

    const total = profile[profile.length - 1].distanceM;
    const road: RoadInterval[] = [];
    const step = 500;
    for (let start = 0; start < total; start += step) {
      const end = Math.min(total, start + step);
      const f = forwardM(route, (start + end) / 2);
      // The last few hundred metres are the resort parking access.
      if (f > route.geodesicDistanceM - 350) {
        road.push({ startM: start, endM: end, material: "unknown", plowStatus: "unknown", hoursSincePlowing: null });
        continue;
      }
      const hours = Math.round((plowStartH + (f / 1000) * 0.45) * 10) / 10;
      road.push({
        startM: start,
        endM: end,
        material: "asphalt",
        plowStatus: hours < 3 ? "plowed" : hours < 6 ? "partially_plowed" : "not_plowed",
        hoursSincePlowing: hours,
      });
    }

    const freezeThaw = clamp(1 - Math.abs(airTemperatureC + 2.5) / 6);
    const snowCoverage: number[] = [];
    const iceCoverage: number[] = [];
    for (const s of profile) {
      const f = forwardM(route, s.distanceM);
      const interval = road.find((x) => s.distanceM >= x.startM && s.distanceM <= x.endM) ?? road[road.length - 1];
      const plowRelief = { plowed: 0.35, partially_plowed: 0.15, not_plowed: 0, unknown: 0.05 }[interval.plowStatus];
      const lapse = (s.elevationM - 216) / 255;
      snowCoverage.push(
        clamp(0.1 + 0.08 * snowfallLast6hCm + 0.3 * lapse + 0.25 * wave(seed, f) - plowRelief),
      );
      iceCoverage.push(clamp(freezeThaw * (0.15 + 0.55 * wave(seed >>> 5, f + 900)) - 0.5 * plowRelief));
    }

    const description =
      airTemperatureC > 0
        ? "Near-freezing, wet surfaces likely refreezing after dark"
        : snowfallLast6hCm > 2
          ? "Recent snowfall, packed snow on higher sections"
          : "Cold and dry, residual snow and isolated ice";
    return {
      conditions: { airTemperatureC, snowDepthCm, snowfallLast6hCm, description },
      snowCoverage,
      iceCoverage,
      road,
    };
  },
};

const TIRE = { summer: 1.9, all_season: 1.3, all_weather: 1.05, winter: 0.78, studded_winter: 0.62 };
const DRIVE = { fwd: 1, rwd: 1.35, awd: 0.8, four_wd: 0.76 };
const DEVICE = { none: 1, snow_socks: 0.78, snow_chains: 0.55 };
const BODY = { sedan: 1.04, hatchback: 1.04, crossover: 0.96, suv: 0.92, pickup: 1.08, van: 1.1 };

export function vehicleMultiplier(v: Vehicle): number {
  return TIRE[v.tireType] * DRIVE[v.drivetrain] * DEVICE[v.tractionDevice] * BODY[v.vehicleType];
}

/** Hand-written stand-in for the v1.0 model. Monotone in the obvious directions, nothing more. */
export function demoEstimate(f: RouteFeatures, v: Vehicle) {
  const terms = {
    steepIce: 2.4 * (f.steepIceDistanceM / f.totalDistanceM),
    ice: 0.9 * f.icyRatio,
    steepSnow: 0.9 * (f.steepSnowDistanceM / f.totalDistanceM),
    snow: 0.35 * f.snowCoveredRatio,
    unplowed: 0.3 * f.unplowedRatio * Math.min(1, f.snowDepthCm / 15),
    grade: 0.02 * Math.max(0, Math.max(f.maxUphillGradePct, f.maxDownhillGradePct) - 4),
  };
  const hazard = Object.values(terms).reduce((a, b) => a + b, 0);
  const m = vehicleMultiplier(v);
  const value = clamp(1 - Math.exp(-1.6 * hazard * m));

  const factors: Factor[] = [
    { label: "Ice on grades above 5%", detail: `${Math.round(f.steepIceDistanceM)} m of icy steep road`, weight: terms.steepIce },
    { label: "Ice coverage", detail: `${Math.round(f.icyRatio * 100)}% of the route`, weight: terms.ice },
    { label: "Snow on grades above 5%", detail: `${Math.round(f.steepSnowDistanceM)} m of snowy steep road`, weight: terms.steepSnow },
    { label: "Snow coverage", detail: `${Math.round(f.snowCoveredRatio * 100)}% of the route`, weight: terms.snow },
    { label: "Unplowed distance", detail: `${Math.round(f.unplowedRatio * 100)}% not plowed`, weight: terms.unplowed },
    { label: "Steepest grade", detail: `${Math.max(f.maxUphillGradePct, f.maxDownhillGradePct).toFixed(1)}%`, weight: terms.grade },
  ];
  const vehicleWeight = hazard * Math.abs(Math.log(m));
  factors.push({
    label: m > 1 ? "Vehicle setup raises the estimate" : "Vehicle setup lowers the estimate",
    detail: `Tires, drivetrain and devices scale the route hazard by ×${m.toFixed(2)}`,
    weight: vehicleWeight,
  });
  const total = factors.reduce((a, b) => a + b.weight, 0) || 1;
  return {
    value,
    source: "demo_heuristic" as const,
    factors: factors
      .map((x) => ({ ...x, weight: x.weight / total }))
      .filter((x) => x.weight > 0.02)
      .sort((a, b) => b.weight - a.weight),
  };
}

export const demoEstimates: EstimateService = {
  estimate: async (features, vehicle) => demoEstimate(features, vehicle),
};

const delay = <T>(value: Promise<T>, ms: number) =>
  value.then((v) => new Promise<T>((resolve) => setTimeout(() => resolve(v), ms)));

/** Demo services; latencyMs mimics a network so loading states are visible. */
export function createDemoServices(latencyMs = 450): Services {
  return {
    mode: "demo",
    routes: demoRoutes,
    terrain: { profile: (r, s) => delay(demoTerrain.profile(r, s), latencyMs / 3) },
    surface: { forecast: (r, d, p) => delay(demoSurface.forecast(r, d, p), latencyMs / 3) },
    estimates: { estimate: (f, v) => delay(demoEstimates.estimate(f, v), latencyMs / 3) },
  };
}
