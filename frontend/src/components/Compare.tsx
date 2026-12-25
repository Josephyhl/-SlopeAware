import { Check } from "lucide-react";
import { useEffect, useState } from "react";
import { label, pct } from "../lib/format";
import { severityOf } from "../services/analysis";
import type { Services } from "../services/types";
import type { Drivetrain, RouteAnalysis, TireType, Vehicle } from "../types";
import { VEHICLE_OPTIONS } from "./Planner";
import { SEVERITY_CLASS, SimBadge, Skeleton } from "./ui";

const TIRES: TireType[] = ["all_season", "all_weather", "winter", "studded_winter"];

interface Props {
  services: Services;
  analysis: RouteAnalysis | null;
  vehicle: Vehicle;
  onVehicle: (v: Vehicle) => void;
}

type Grid = Record<string, number>;
const key = (d: Drivetrain, t: TireType) => `${d}:${t}`;

export default function Compare({ services, analysis, vehicle, onVehicle }: Props) {
  const [grid, setGrid] = useState<Grid | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!analysis) return;
    let cancelled = false;
    setGrid(null);
    setError(null);
    const jobs = VEHICLE_OPTIONS.drivetrain.flatMap((d) =>
      TIRES.map(async (t) => {
        const e = await services.estimates.estimate(analysis.features, { ...vehicle, drivetrain: d, tireType: t });
        return [key(d, t), e.value] as const;
      }),
    );
    Promise.all(jobs)
      .then((rows) => !cancelled && setGrid(Object.fromEntries(rows)))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [services, analysis, vehicle]);

  if (!analysis)
    return (
      <p className="rounded-2xl border border-dashed border-slate-200 px-4 py-6 text-center text-xs leading-snug text-slate-500">
        Analyze the route first. The comparison reuses its terrain and surface conditions.
      </p>
    );

  return (
    <div className="space-y-4">
      <div className="flex items-start justify-between gap-3">
        <p className="text-xs leading-snug text-slate-500">
          Same route, departure and conditions for the {label(vehicle.vehicleType)} with{" "}
          {vehicle.tractionDevice === "none" ? "no traction devices" : label(vehicle.tractionDevice).toLowerCase()}. Select a cell to use that setup.
        </p>
        <SimBadge>Demo heuristic</SimBadge>
      </div>
      {error && <p role="alert" className="text-xs text-red-700">{error}</p>}
      {!grid && !error && <Skeleton className="h-52" />}
      {grid && (
        <table className="w-full table-fixed border-separate border-spacing-1 text-center">
          <caption className="sr-only">Simulated exceedance by drivetrain and tire type</caption>
          <thead>
            <tr>
              <th className="w-14" />
              {TIRES.map((t) => (
                <th key={t} scope="col" className="pb-1 text-[11px] font-medium leading-tight text-slate-500">
                  {label(t)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {VEHICLE_OPTIONS.drivetrain.map((d) => (
              <tr key={d}>
                <th scope="row" className="text-left text-xs font-medium text-navy">{label(d)}</th>
                {TIRES.map((t) => {
                  const v = grid[key(d, t)];
                  const current = vehicle.drivetrain === d && vehicle.tireType === t;
                  const sev = severityOf(v);
                  return (
                    <td key={t} className="p-0">
                      <button
                        type="button"
                        onClick={() => onVehicle({ ...vehicle, drivetrain: d, tireType: t })}
                        aria-label={`${label(d)} with ${label(t)} tires: ${pct(v)}`}
                        aria-pressed={current}
                        className={`relative w-full rounded-lg py-2 text-[13px] font-semibold tabular-nums transition hover:ring-2 hover:ring-primary/40 ${current ? "bg-navy text-white" : "bg-canvas text-navy"}`}
                      >
                        <span className={`absolute left-1.5 top-1.5 h-1.5 w-1.5 rounded-full ${SEVERITY_CLASS[sev]}`} />
                        {pct(v)}
                        {current && <Check size={11} className="absolute right-1.5 top-1.5" />}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {grid && (
        <div className="flex gap-4 text-xs text-slate-500">
          {(["low", "moderate", "high"] as const).map((sev) => (
            <span key={sev} className="inline-flex items-center gap-1.5">
              <span className={`h-2 w-2 rounded-full ${SEVERITY_CLASS[sev]}`} />
              {label(sev)}
            </span>
          ))}
        </div>
      )}
      <p className="text-[11px] leading-snug text-slate-400">
        Values are synthetic exceedance shares from a demo formula, useful only for relative
        comparison. They are not crash probabilities or recommendations.
      </p>
    </div>
  );
}
