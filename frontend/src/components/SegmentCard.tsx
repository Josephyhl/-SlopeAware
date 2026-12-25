import { X } from "lucide-react";
import { grade, label, pct } from "../lib/format";
import type { Segment } from "../types";
import { SeverityDot, SimBadge } from "./ui";

export default function SegmentCard({ segment, onClose }: { segment: Segment; onClose: () => void }) {
  const rows: [string, string][] = [
    ["Max grade", grade(segment.maxGradePct)],
    ["Snow coverage", pct(segment.snowCoverage)],
    ["Ice coverage", pct(segment.iceCoverage)],
    ["Material", label(segment.material)],
    ["Plowing", label(segment.plowStatus)],
    ["Since plowing", segment.hoursSincePlowing === null ? "Unknown" : `${segment.hoursSincePlowing.toFixed(1)} h`],
  ];
  return (
    <div role="dialog" aria-label="Segment details" className="w-72 animate-fade-up rounded-2xl bg-white p-4 shadow-panel">
      <div className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 text-[13px] font-semibold text-navy">
            <SeverityDot severity={segment.severity} />
            {label(segment.severity)} demand
          </div>
          <div className="text-xs tabular-nums text-slate-500">
            km {(segment.startM / 1000).toFixed(2)} – {(segment.endM / 1000).toFixed(2)}
          </div>
        </div>
        <button type="button" onClick={onClose} aria-label="Close segment details" className="grid h-7 w-7 place-items-center rounded-lg text-slate-400 hover:bg-canvas hover:text-navy">
          <X size={15} />
        </button>
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-2">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt className="text-[11px] text-slate-500">{k}</dt>
            <dd className="text-[13px] font-medium tabular-nums text-navy">{v}</dd>
          </div>
        ))}
      </dl>
      <div className="mt-3">
        <SimBadge>Simulated segment data</SimBadge>
      </div>
    </div>
  );
}
