import { km } from "../lib/format";
import type { Route } from "../types";
import { RealBadge, SimBadge } from "./ui";

const ROWS: { item: string; real: boolean; source: string }[] = [
  { item: "Route geometry, distance, duration", real: true, source: "OSRM driving route (Phase 9A)" },
  { item: "Origin address", real: true, source: "Nominatim geocoding of 51 Main Street" },
  { item: "Destination", real: true, source: "OpenStreetMap parking lot, way 1241791965" },
  { item: "Elevation and grade", real: false, source: "Deterministic fixture, not DEM data" },
  { item: "Weather, snow and ice", real: false, source: "Fixture seeded by departure date and hour" },
  { item: "Road material and plowing", real: false, source: "Fixture, not maintenance records" },
  { item: "Exceedance estimate", real: false, source: "Hand-written demo formula, not model v1.0" },
];

export default function DataSources({ route }: { route: Route | null }) {
  return (
    <div className="space-y-5 text-[13px]">
      <section>
        <h3 className="mb-2 font-semibold">What is real and what is simulated</h3>
        <ul className="divide-y divide-slate-100 rounded-xl ring-1 ring-slate-200/80">
          {ROWS.map((r) => (
            <li key={r.item} className="flex items-start gap-3 px-3 py-2">
              <div className="min-w-0 flex-1">
                <div className="font-medium text-navy">{r.item}</div>
                <div className="text-xs text-slate-500">{r.source}</div>
              </div>
              {r.real ? <RealBadge>Real</RealBadge> : <SimBadge />}
            </li>
          ))}
        </ul>
      </section>

      {route && (
        <section>
          <h3 className="mb-2 font-semibold">Route record</h3>
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-xs">
            <dt className="text-slate-500">OSRM distance</dt>
            <dd className="tabular-nums">{route.osrmDistanceM.toFixed(1)} m ({km(route.osrmDistanceM)})</dd>
            <dt className="text-slate-500">Geodesic length</dt>
            <dd className="tabular-nums">{route.geodesicDistanceM.toFixed(1)} m</dd>
            <dt className="text-slate-500">OSRM duration</dt>
            <dd className="tabular-nums">{route.osrmDurationS.toFixed(1)} s</dd>
            <dt className="text-slate-500">Points</dt>
            <dd className="tabular-nums">{route.coordinates.length} (full OSRM geometry)</dd>
            <dt className="text-slate-500">Start snapped</dt>
            <dd className="tabular-nums">{route.origin.snapDistanceM.toFixed(1)} m from request</dd>
            <dt className="text-slate-500">End snapped</dt>
            <dd className="tabular-nums">{route.destination.snapDistanceM.toFixed(1)} m from request</dd>
            <dt className="text-slate-500">License</dt>
            <dd>{route.source.license}</dd>
          </dl>
        </section>
      )}

      <section className="space-y-2 text-xs leading-relaxed text-slate-600">
        <h3 className="text-[13px] font-semibold text-navy">About the model</h3>
        <p>
          SlopeAware's frozen research model v1.0 approximates a synthetic physical simulator. It
          estimates the share of 2,000 Monte Carlo trials in which a simulated vehicle exceeds a
          traction, braking, cornering, hill-start or clearance limit. It has not been validated
          against real driving outcomes.
        </p>
        <p>
          It is not an accident probability and not navigation or safety advice. Check current
          road reports and local advisories before winter travel.
        </p>
        <p className="text-slate-400">
          This demo does not call the model. A backend endpoint can replace the demo services
          without changing the interface.
        </p>
      </section>
    </div>
  );
}
