import stowe from "../data/stowe_route.json";
import type { Vehicle } from "../types";
import { analyzeRoute } from "./analysis";
import { DEMO_PLACES, UnsupportedRouteError, createDemoServices, demoEstimate, demoRoutes, demoSurface, demoTerrain } from "./demo";
import type { RouteFeatures } from "./types";

const [A, B] = DEMO_PLACES.map((p) => p.id);
const vehicle: Vehicle = { vehicleType: "suv", drivetrain: "awd", tireType: "all_season", tractionDevice: "none" };
const features: RouteFeatures = {
  totalDistanceM: 12000,
  maxUphillGradePct: 7,
  maxDownhillGradePct: 3,
  snowCoveredRatio: 0.5,
  icyRatio: 0.2,
  steepIceDistanceM: 300,
  steepSnowDistanceM: 900,
  unplowedRatio: 0.3,
  snowDepthCm: 12,
};

describe("demo route service", () => {
  it("serves the real Phase 9A route unchanged", async () => {
    const route = await demoRoutes.getRoute(A, B);
    const line = stowe.features.find((f) => f.properties.role === "route")!;
    expect(route.coordinates).toHaveLength(425);
    expect(route.coordinates[0]).toEqual(line.geometry.coordinates[0]);
    expect(route.osrmDistanceM).toBe(12337.5);
    expect(route.osrmDurationS).toBe(1056.9);
    expect(route.origin.snapped).toEqual([-72.686255, 44.465633]);
    // Haversine stays within 0.5% of the WGS84 geodesic length.
    const along = route.distanceAlongM[route.distanceAlongM.length - 1];
    expect(Math.abs(along - route.geodesicDistanceM) / route.geodesicDistanceM).toBeLessThan(0.005);
  });

  it("reverses the same geometry when swapped", async () => {
    const forward = await demoRoutes.getRoute(A, B);
    const back = await demoRoutes.getRoute(B, A);
    expect(back.reversed).toBe(true);
    expect(back.origin.id).toBe(B);
    expect(back.coordinates[0]).toEqual(forward.coordinates[424]);
  });

  it("refuses routes it does not have", async () => {
    await expect(demoRoutes.getRoute(A, A)).rejects.toBeInstanceOf(UnsupportedRouteError);
    await expect(demoRoutes.getRoute(A, "boston")).rejects.toThrow(/Demo mode/);
  });
});

describe("demo fixtures", () => {
  it("are deterministic and depend on departure", async () => {
    const route = await demoRoutes.getRoute(A, B);
    const profile = await demoTerrain.profile(route, 25);
    expect(profile).toEqual(await demoTerrain.profile(route, 25));
    const a = await demoSurface.forecast(route, "2027-01-16T07:30", profile);
    expect(a).toEqual(await demoSurface.forecast(route, "2027-01-16T07:30", profile));
    const b = await demoSurface.forecast(route, "2027-02-03T07:30", profile);
    expect(b.snowCoverage).not.toEqual(a.snowCoverage);
    for (const x of [...a.snowCoverage, ...a.iceCoverage]) expect(x).toBeGreaterThanOrEqual(0);
  });

  it("labels the estimate as a demo heuristic in [0, 1]", () => {
    const e = demoEstimate(features, vehicle);
    expect(e.source).toBe("demo_heuristic");
    expect(e.value).toBeGreaterThan(0);
    expect(e.value).toBeLessThan(1);
    expect(e.factors.reduce((s, f) => s + f.weight, 0)).toBeLessThanOrEqual(1 + 1e-9);
  });

  it("moves in the expected direction with vehicle setup", () => {
    const v = (patch: Partial<Vehicle>) => demoEstimate(features, { ...vehicle, ...patch }).value;
    expect(v({ tireType: "winter" })).toBeLessThan(v({}));
    expect(v({ tractionDevice: "snow_chains" })).toBeLessThan(v({}));
    expect(v({ drivetrain: "rwd" })).toBeGreaterThan(v({}));
    const dry = { ...features, snowCoveredRatio: 0, icyRatio: 0, steepIceDistanceM: 0, steepSnowDistanceM: 0, unplowedRatio: 0, maxUphillGradePct: 3 };
    expect(demoEstimate(dry, vehicle).value).toBe(0);
  });
});

describe("analyzeRoute", () => {
  it("covers the route with segments and mirrors grades when reversed", async () => {
    const services = createDemoServices(0);
    const forward = await analyzeRoute(services, await demoRoutes.getRoute(A, B), "2027-01-16T07:30", vehicle);
    const back = await analyzeRoute(services, await demoRoutes.getRoute(B, A), "2027-01-16T07:30", vehicle);
    const segs = forward.segments;
    expect(segs[0].startM).toBe(0);
    expect(segs[segs.length - 1].endM).toBeCloseTo(forward.profile[forward.profile.length - 1].distanceM);
    expect(forward.summary.elevationGainM).toBeGreaterThan(forward.summary.elevationLossM);
    expect(back.summary.maxUphillGradePct).toBeCloseTo(forward.summary.maxDownhillGradePct, 0);
    expect(forward.simulated.estimate).toBe(true);
    const share = Object.values(forward.summary.plowShare).reduce((a, b) => a + b, 0);
    expect(share).toBeCloseTo(1);
  });
});
