import type {
  Conditions,
  ExceedanceEstimate,
  Material,
  Place,
  PlowStatus,
  Route,
  Vehicle,
} from "../types";

/** Shapes a future FastAPI backend should return; the demo services implement them locally. */

export interface RouteService {
  /** Places the service can route between. The demo has only the two Phase 9A endpoints. */
  places(): Place[];
  getRoute(originId: string, destinationId: string): Promise<Route>;
}

export interface ElevationSample {
  distanceM: number;
  elevationM: number;
}

export interface TerrainService {
  profile(route: Route, spacingM: number): Promise<ElevationSample[]>;
}

export interface RoadInterval {
  startM: number;
  endM: number;
  material: Material;
  plowStatus: PlowStatus;
  hoursSincePlowing: number | null;
}

export interface SurfaceForecast {
  conditions: Conditions;
  snowCoverage: number[];
  iceCoverage: number[];
  road: RoadInterval[];
}

export interface SurfaceService {
  forecast(route: Route, departure: string, profile: ElevationSample[]): Promise<SurfaceForecast>;
}

/** A few of the 84 v1.0 model inputs, enough for the demo heuristic and the factor list. */
export interface RouteFeatures {
  totalDistanceM: number;
  maxUphillGradePct: number;
  maxDownhillGradePct: number;
  snowCoveredRatio: number;
  icyRatio: number;
  steepIceDistanceM: number;
  steepSnowDistanceM: number;
  unplowedRatio: number;
  snowDepthCm: number;
}

export interface EstimateService {
  estimate(features: RouteFeatures, vehicle: Vehicle): Promise<ExceedanceEstimate>;
}

export interface Services {
  mode: "demo" | "live";
  routes: RouteService;
  terrain: TerrainService;
  surface: SurfaceService;
  estimates: EstimateService;
}
