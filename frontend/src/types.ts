import type { RouteFeatures } from "./services/types";

export type LonLat = [number, number];

export type VehicleType = "sedan" | "hatchback" | "crossover" | "suv" | "pickup" | "van";
export type Drivetrain = "fwd" | "rwd" | "awd" | "four_wd";
export type TireType = "summer" | "all_season" | "all_weather" | "winter" | "studded_winter";
export type TractionDevice = "none" | "snow_socks" | "snow_chains";

export interface Vehicle {
  vehicleType: VehicleType;
  drivetrain: Drivetrain;
  tireType: TireType;
  tractionDevice: TractionDevice;
}

export interface Place {
  id: string;
  name: string;
  detail: string;
  requested: LonLat;
  snapped: LonLat;
  snapDistanceM: number;
}

/** Real OSRM route from Phase 9A, optionally reversed. */
export interface Route {
  id: string;
  origin: Place;
  destination: Place;
  coordinates: LonLat[];
  distanceAlongM: number[];
  osrmDistanceM: number;
  osrmDurationS: number;
  geodesicDistanceM: number;
  reversed: boolean;
  source: { router: string; geocoder: string; license: string; retrieved: string };
}

export interface ProfileSample {
  distanceM: number;
  elevationM: number;
  gradePct: number;
  snowCoverage: number;
  iceCoverage: number;
}

export type Severity = "low" | "moderate" | "high";
export type Material = "asphalt" | "concrete" | "unknown";
export type PlowStatus = "plowed" | "partially_plowed" | "not_plowed" | "unknown";

export interface Segment {
  id: number;
  startM: number;
  endM: number;
  coordinates: LonLat[];
  maxGradePct: number;
  meanGradePct: number;
  snowCoverage: number;
  iceCoverage: number;
  material: Material;
  plowStatus: PlowStatus;
  hoursSincePlowing: number | null;
  score: number;
  severity: Severity;
}

export interface Conditions {
  airTemperatureC: number;
  snowDepthCm: number;
  snowfallLast6hCm: number;
  description: string;
}

export interface Factor {
  label: string;
  detail: string;
  weight: number;
}

/**
 * Route-level exceedance estimate. In demo mode `source` is "demo_heuristic": a hand-written
 * formula, not the v1.0 model. Even the model only estimates the share of synthetic simulator
 * trials that exceed a vehicle limit; it is not a probability of a crash.
 */
export interface ExceedanceEstimate {
  value: number;
  source: "demo_heuristic" | "model_v1";
  factors: Factor[];
}

export interface RouteAnalysis {
  route: Route;
  departure: string;
  vehicle: Vehicle;
  profile: ProfileSample[];
  segments: Segment[];
  conditions: Conditions;
  summary: {
    maxUphillGradePct: number;
    maxDownhillGradePct: number;
    elevationGainM: number;
    elevationLossM: number;
    snowCoverage: number;
    iceCoverage: number;
    materialShare: Record<Material, number>;
    plowShare: Record<PlowStatus, number>;
  };
  features: RouteFeatures;
  estimate: ExceedanceEstimate;
  simulated: {
    elevation: true;
    weather: true;
    surface: true;
    estimate: boolean;
  };
}
