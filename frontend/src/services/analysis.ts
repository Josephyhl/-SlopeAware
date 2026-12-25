import { sliceLine } from "../lib/geo";
import type {
  Material,
  PlowStatus,
  ProfileSample,
  Route,
  RouteAnalysis,
  Segment,
  Severity,
  Vehicle,
} from "../types";
import type { RouteFeatures, Services } from "./types";

export const SAMPLE_SPACING_M = 25;
export const SEGMENT_LENGTH_M = 250;
const STEEP_PCT = 5;

export function severityOf(score: number): Severity {
  return score < 0.25 ? "low" : score < 0.45 ? "moderate" : "high";
}

function grades(elevation: number[], spacing: number): number[] {
  const n = elevation.length;
  return elevation.map((_, i) => {
    const a = Math.max(0, i - 2);
    const b = Math.min(n - 1, i + 2);
    return b > a ? (100 * (elevation[b] - elevation[a])) / ((b - a) * spacing) : 0;
  });
}

function share<K extends string>(keys: readonly K[], items: { key: K; length: number }[]) {
  const total = items.reduce((a, b) => a + b.length, 0) || 1;
  const out = Object.fromEntries(keys.map((k) => [k, 0])) as Record<K, number>;
  for (const { key, length } of items) out[key] += length / total;
  return out;
}

export function buildSegments(route: Route, profile: ProfileSample[], road: { startM: number; endM: number; material: Material; plowStatus: PlowStatus; hoursSincePlowing: number | null }[]): Segment[] {
  const total = profile[profile.length - 1].distanceM;
  const segments: Segment[] = [];
  for (let start = 0, id = 0; start < total - 1; start += SEGMENT_LENGTH_M, id++) {
    const end = Math.min(total, start + SEGMENT_LENGTH_M);
    const samples = profile.filter((s) => s.distanceM >= start && s.distanceM <= end);
    const mid = (start + end) / 2;
    const interval = road.find((r) => mid >= r.startM && mid <= r.endM) ?? road[road.length - 1];
    const mean = (f: (s: ProfileSample) => number) => samples.reduce((a, s) => a + f(s), 0) / samples.length;
    const maxGradePct = samples.reduce((a, s) => (Math.abs(s.gradePct) > Math.abs(a) ? s.gradePct : a), 0);
    const snowCoverage = mean((s) => s.snowCoverage);
    const iceCoverage = mean((s) => s.iceCoverage);
    const score = Math.min(1, 0.55 * iceCoverage + 0.25 * snowCoverage + 0.35 * Math.min(1, Math.abs(maxGradePct) / 10) * Math.max(iceCoverage, snowCoverage) + 0.1 * Math.min(1, Math.abs(maxGradePct) / 10));
    segments.push({
      id,
      startM: start,
      endM: end,
      coordinates: sliceLine(route.coordinates, route.distanceAlongM, start, end),
      maxGradePct,
      meanGradePct: mean((s) => s.gradePct),
      snowCoverage,
      iceCoverage,
      material: interval.material,
      plowStatus: interval.plowStatus,
      hoursSincePlowing: interval.hoursSincePlowing,
      score,
      severity: severityOf(score),
    });
  }
  return segments;
}

export function routeFeatures(profile: ProfileSample[], segments: Segment[], snowDepthCm: number): RouteFeatures {
  const spacing = profile[1].distanceM - profile[0].distanceM;
  const total = profile[profile.length - 1].distanceM;
  let steepIce = 0;
  let steepSnow = 0;
  for (const s of profile) {
    if (Math.abs(s.gradePct) >= STEEP_PCT) {
      steepIce += spacing * s.iceCoverage;
      steepSnow += spacing * s.snowCoverage;
    }
  }
  const len = (s: Segment) => s.endM - s.startM;
  const unplowed = segments.filter((s) => s.plowStatus === "not_plowed").reduce((a, s) => a + len(s), 0);
  const avg = (f: (s: ProfileSample) => number) => profile.reduce((a, s) => a + f(s), 0) / profile.length;
  return {
    totalDistanceM: total,
    maxUphillGradePct: Math.max(0, ...profile.map((s) => s.gradePct)),
    maxDownhillGradePct: Math.max(0, ...profile.map((s) => -s.gradePct)),
    snowCoveredRatio: avg((s) => s.snowCoverage),
    icyRatio: avg((s) => s.iceCoverage),
    steepIceDistanceM: steepIce,
    steepSnowDistanceM: steepSnow,
    unplowedRatio: unplowed / total,
    snowDepthCm,
  };
}

export async function analyzeRoute(services: Services, route: Route, departure: string, vehicle: Vehicle): Promise<RouteAnalysis> {
  const elevation = await services.terrain.profile(route, SAMPLE_SPACING_M);
  const forecast = await services.surface.forecast(route, departure, elevation);
  const g = grades(elevation.map((e) => e.elevationM), SAMPLE_SPACING_M);
  const profile: ProfileSample[] = elevation.map((e, i) => ({
    distanceM: e.distanceM,
    elevationM: e.elevationM,
    gradePct: g[i],
    snowCoverage: forecast.snowCoverage[i],
    iceCoverage: forecast.iceCoverage[i],
  }));
  const segments = buildSegments(route, profile, forecast.road);
  const features = routeFeatures(profile, segments, forecast.conditions.snowDepthCm);
  const estimate = await services.estimates.estimate(features, vehicle);

  let gain = 0;
  let loss = 0;
  for (let i = 1; i < profile.length; i++) {
    const dz = profile[i].elevationM - profile[i - 1].elevationM;
    if (dz > 0) gain += dz;
    else loss -= dz;
  }
  const len = (s: Segment) => s.endM - s.startM;
  return {
    route,
    departure,
    vehicle,
    profile,
    segments,
    conditions: forecast.conditions,
    summary: {
      maxUphillGradePct: features.maxUphillGradePct,
      maxDownhillGradePct: features.maxDownhillGradePct,
      elevationGainM: gain,
      elevationLossM: loss,
      snowCoverage: features.snowCoveredRatio,
      iceCoverage: features.icyRatio,
      materialShare: share(["asphalt", "concrete", "unknown"] as const, segments.map((s) => ({ key: s.material, length: len(s) }))),
      plowShare: share(["plowed", "partially_plowed", "not_plowed", "unknown"] as const, segments.map((s) => ({ key: s.plowStatus, length: len(s) }))),
    },
    features,
    estimate,
    simulated: { elevation: true, weather: true, surface: true, estimate: estimate.source !== "model_v1" },
  };
}
