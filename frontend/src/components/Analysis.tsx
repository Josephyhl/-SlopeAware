import { AlertTriangle, Info, RotateCw, Snowflake, Thermometer } from "lucide-react";
import { duration, grade, km, label, pct } from "../lib/format";
import { severityOf } from "../services/analysis";
import type { Material, PlowStatus, Route, RouteAnalysis } from "../types";
import { Bar, RealBadge, SectionTitle, SEVERITY_CLASS, SeverityDot, SimBadge, Skeleton, Stat } from "./ui";

export type AnalysisState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; analysis: RouteAnalysis; stale: boolean };

export function RouteHeader({ route }: { route: Route }) {
  return (
    <div className="rounded-2xl bg-ice/60 px-4 py-3 ring-1 ring-blue-100">
      <div className="flex items-start justify-between gap-3">
        <Stat label="Distance" value={km(route.osrmDistanceM)} />
        <Stat label="Est. duration" value={duration(route.osrmDurationS)} />
        <RealBadge>Real route</RealBadge>
      </div>
      <p className="mt-2 text-[11px] leading-snug text-slate-500">
        OSRM driving route on OpenStreetMap data, retrieved {route.source.retrieved}.
        {route.reversed && " Shown in reverse; distance and duration are OSRM's values for the opposite direction."}
      </p>
    </div>
  );
}

const PLOW_CLASS: Record<PlowStatus, string> = {
  plowed: "bg-sev-low",
  partially_plowed: "bg-sev-moderate",
  not_plowed: "bg-sev-high",
  unknown: "bg-slate-300",
};
const MATERIAL_CLASS: Record<Material, string> = { asphalt: "bg-navy", concrete: "bg-slate-400", unknown: "bg-slate-200" };

function ShareBar<K extends string>({ share, classes }: { share: Record<K, number>; classes: Record<K, string> }) {
  const keys = (Object.keys(share) as K[]).filter((k) => share[k] > 0.001);
  return (
    <div>
      <div className="flex h-2 overflow-hidden rounded-full bg-slate-100">
        {keys.map((k) => (
          <div key={k} className={classes[k]} style={{ width: `${share[k] * 100}%` }} />
        ))}
      </div>
      <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1">
        {keys.map((k) => (
          <span key={k} className="inline-flex items-center gap-1.5 text-xs text-slate-600">
            <span className={`h-2 w-2 rounded-full ${classes[k]}`} />
            {label(k)} {pct(share[k])}
          </span>
        ))}
      </div>
    </div>
  );
}

export function EstimateCard({ analysis }: { analysis: RouteAnalysis }) {
  const { estimate } = analysis;
  const severity = severityOf(estimate.value);
  return (
    <section aria-labelledby="estimate-title" className="rounded-2xl bg-white p-4 ring-1 ring-slate-200/80">
      <div className="flex items-center justify-between gap-2">
        <h3 id="estimate-title" className="text-[13px] font-semibold text-navy">
          Simulated exceedance
        </h3>
        <SimBadge>{estimate.source === "demo_heuristic" ? "Demo heuristic" : "Model v1.0 · synthetic"}</SimBadge>
      </div>
      <div className="mt-2 flex items-baseline gap-2">
        <span className="text-[34px] font-semibold leading-none tabular-nums text-navy">{pct(estimate.value)}</span>
        <span className="inline-flex items-center gap-1.5 text-[13px] text-slate-600">
          <SeverityDot severity={severity} />
          {label(severity)}
        </span>
      </div>
      <div className="mt-3">
        <Bar value={estimate.value} className={SEVERITY_CLASS[severity]} />
      </div>
      <p className="mt-3 text-[12px] leading-snug text-slate-500">
        Share of synthetic simulator trials in which this vehicle would exceed a traction, braking,
        cornering or hill-start limit somewhere on the route.{" "}
        <strong className="font-medium text-slate-600">
          Not a crash probability and not safety advice.
        </strong>{" "}
        {estimate.source === "demo_heuristic" &&
          "This demo value comes from a hand-written formula on simulated inputs, not from the frozen v1.0 model."}
      </p>
    </section>
  );
}

export function Factors({ analysis }: { analysis: RouteAnalysis }) {
  return (
    <section>
      <SectionTitle aside={<SimBadge />}>Key contributing factors</SectionTitle>
      <ul className="space-y-2.5">
        {analysis.estimate.factors.slice(0, 5).map((f) => (
          <li key={f.label}>
            <div className="flex items-baseline justify-between gap-2 text-[13px]">
              <span className="font-medium text-navy">{f.label}</span>
              <span className="tabular-nums text-xs text-slate-500">{pct(f.weight)}</span>
            </div>
            <div className="mt-1 mb-0.5">
              <Bar value={f.weight} />
            </div>
            <div className="text-xs text-slate-500">{f.detail}</div>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function AnalysisBody({ state, onSelectSegment, onRetry }: { state: AnalysisState; onSelectSegment: (id: number) => void; onRetry: () => void }) {
  if (state.status === "idle")
    return (
      <div className="rounded-2xl border border-dashed border-slate-200 px-4 py-6 text-center">
        <Snowflake className="mx-auto text-primary/60" size={22} aria-hidden />
        <p className="mt-2 text-[13px] font-medium text-navy">No analysis yet</p>
        <p className="mt-1 text-xs leading-snug text-slate-500">
          Choose a departure time and vehicle, then analyze the route to see grades, surface
          conditions and the simulated exceedance estimate.
        </p>
      </div>
    );
  if (state.status === "loading")
    return (
      <div className="space-y-3" aria-busy="true" aria-label="Loading analysis">
        <Skeleton className="h-36" />
        <Skeleton className="h-20" />
        <Skeleton className="h-28" />
      </div>
    );
  if (state.status === "error")
    return (
      <div role="alert" className="rounded-2xl bg-red-50 p-4 ring-1 ring-red-100">
        <div className="flex items-center gap-2 text-[13px] font-semibold text-red-700">
          <AlertTriangle size={15} /> Analysis failed
        </div>
        <p className="mt-1 text-xs text-red-700">{state.message}</p>
        <button type="button" onClick={onRetry} className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-white px-3 py-1.5 text-xs font-medium text-red-700 ring-1 ring-red-200 hover:bg-red-50">
          <RotateCw size={13} /> Try again
        </button>
      </div>
    );

  const { analysis, stale } = state;
  const s = analysis.summary;
  const worst = [...analysis.segments].sort((a, b) => b.score - a.score).slice(0, 3);
  return (
    <div className={`space-y-5 transition-opacity ${stale ? "opacity-60" : ""}`}>
      {stale && (
        <p className="flex items-center gap-2 rounded-xl bg-amber-50 px-3 py-2 text-xs text-amber-800 ring-1 ring-amber-200">
          <Info size={14} className="shrink-0" /> Route or departure changed. Analyze again to update.
        </p>
      )}
      <EstimateCard analysis={analysis} />

      <section>
        <SectionTitle aside={<SimBadge>Simulated elevation</SimBadge>}>Terrain</SectionTitle>
        <div className="grid grid-cols-3 gap-3">
          <Stat label="Max uphill" value={grade(s.maxUphillGradePct)} />
          <Stat label="Max downhill" value={grade(s.maxDownhillGradePct)} />
          <Stat label="Gain" value={`${Math.round(s.elevationGainM)} m`} />
        </div>
      </section>

      <section>
        <SectionTitle aside={<SimBadge>Simulated weather</SimBadge>}>Surface conditions</SectionTitle>
        <div className="mb-3 flex items-center gap-3 rounded-xl bg-canvas px-3 py-2 text-xs text-slate-600">
          <Thermometer size={14} className="shrink-0 text-slate-400" />
          <span className="whitespace-nowrap tabular-nums">{analysis.conditions.airTemperatureC.toFixed(0)} °C</span>
          <span className="h-3 w-px bg-slate-200" />
          <span className="whitespace-nowrap tabular-nums">{analysis.conditions.snowDepthCm} cm snow</span>
          <span className="h-3 w-px bg-slate-200" />
          <span className="truncate">{analysis.conditions.description}</span>
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <div className="mb-1 flex justify-between text-xs"><span className="text-slate-500">Snow coverage</span><span className="font-medium tabular-nums">{pct(s.snowCoverage)}</span></div>
            <Bar value={s.snowCoverage} className="bg-sky-400" />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-xs"><span className="text-slate-500">Ice coverage</span><span className="font-medium tabular-nums">{pct(s.iceCoverage)}</span></div>
            <Bar value={s.iceCoverage} className="bg-indigo-500" />
          </div>
        </div>
        <div className="mt-4 space-y-3">
          <div>
            <div className="mb-1.5 text-xs text-slate-500">Road material</div>
            <ShareBar share={s.materialShare} classes={MATERIAL_CLASS} />
          </div>
          <div>
            <div className="mb-1.5 text-xs text-slate-500">Plowing status</div>
            <ShareBar share={s.plowShare} classes={PLOW_CLASS} />
          </div>
        </div>
      </section>

      <Factors analysis={analysis} />

      <section>
        <SectionTitle>Most demanding segments</SectionTitle>
        <ul className="divide-y divide-slate-100 rounded-xl ring-1 ring-slate-200/80">
          {worst.map((seg) => (
            <li key={seg.id}>
              <button type="button" onClick={() => onSelectSegment(seg.id)} className="flex w-full items-center gap-3 px-3 py-2 text-left hover:bg-canvas">
                <SeverityDot severity={seg.severity} />
                <span className="flex-1 text-[13px] text-navy">
                  km {(seg.startM / 1000).toFixed(2)}–{(seg.endM / 1000).toFixed(2)}
                </span>
                <span className="text-xs tabular-nums text-slate-500">
                  {grade(seg.maxGradePct)} · ice {pct(seg.iceCoverage)}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
