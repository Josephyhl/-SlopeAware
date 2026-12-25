import { FlaskConical } from "lucide-react";
import type { ReactNode } from "react";
import type { Severity } from "../types";

export function SimBadge({ children = "Simulated" }: { children?: ReactNode }) {
  return (
    <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-800 ring-1 ring-amber-200">
      <FlaskConical size={11} aria-hidden />
      {children}
    </span>
  );
}

export function RealBadge({ children = "OSRM" }: { children?: ReactNode }) {
  return (
    <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full bg-ice px-2 py-0.5 text-[11px] font-medium text-primary ring-1 ring-blue-200">
      {children}
    </span>
  );
}

export function Stat(props: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">{props.label}</div>
      <div className="mt-0.5 truncate text-[17px] font-semibold tabular-nums text-navy">{props.value}</div>
      {props.sub && <div className="text-xs text-slate-500">{props.sub}</div>}
    </div>
  );
}

export function SectionTitle(props: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-2 flex items-center justify-between gap-2">
      <h3 className="text-[13px] font-semibold text-navy">{props.children}</h3>
      {props.aside}
    </div>
  );
}

export const SEVERITY_CLASS: Record<Severity, string> = {
  low: "bg-sev-low",
  moderate: "bg-sev-moderate",
  high: "bg-sev-high",
};

export function SeverityDot({ severity }: { severity: Severity }) {
  return <span className={`inline-block h-2.5 w-2.5 shrink-0 rounded-full ${SEVERITY_CLASS[severity]}`} aria-hidden />;
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse rounded-lg bg-slate-100 ${className}`} />;
}

export function Bar({ value, className = "bg-primary" }: { value: number; className?: string }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
      <div className={`h-full rounded-full ${className}`} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
    </div>
  );
}
