import { ArrowUpDown, CalendarClock, Car, ChevronDown, Loader2, Route as RouteIcon } from "lucide-react";
import { useState } from "react";
import { label } from "../lib/format";
import type { Drivetrain, Place, TireType, TractionDevice, Vehicle, VehicleType } from "../types";
import LocationField from "./LocationField";

export const VEHICLE_OPTIONS = {
  vehicleType: ["sedan", "hatchback", "crossover", "suv", "pickup", "van"] as VehicleType[],
  drivetrain: ["fwd", "rwd", "awd", "four_wd"] as Drivetrain[],
  tireType: ["summer", "all_season", "all_weather", "winter", "studded_winter"] as TireType[],
  tractionDevice: ["none", "snow_socks", "snow_chains"] as TractionDevice[],
};

const FIELD_LABELS: Record<keyof Vehicle, string> = {
  vehicleType: "Vehicle",
  drivetrain: "Drivetrain",
  tireType: "Tires",
  tractionDevice: "Traction devices",
};

interface Props {
  places: Place[];
  originId: string | null;
  destinationId: string | null;
  departure: string;
  vehicle: Vehicle;
  busy: boolean;
  blockedReason: string | null;
  onOrigin: (id: string | null) => void;
  onDestination: (id: string | null) => void;
  onSwap: () => void;
  onDeparture: (value: string) => void;
  onVehicle: (vehicle: Vehicle) => void;
  onAnalyze: () => void;
}

export function vehicleSummary(v: Vehicle) {
  const device = v.tractionDevice === "none" ? "no devices" : label(v.tractionDevice).toLowerCase();
  return `${label(v.vehicleType)} · ${label(v.drivetrain)} · ${label(v.tireType)} tires · ${device}`;
}

export default function Planner(p: Props) {
  const [open, setOpen] = useState(false);
  return (
    <form
      className="space-y-3"
      onSubmit={(e) => {
        e.preventDefault();
        p.onAnalyze();
      }}
    >
      <div className="relative rounded-2xl bg-canvas ring-1 ring-slate-200/70">
        <LocationField label="Origin" icon="start" places={p.places} value={p.originId} onChange={p.onOrigin} />
        <div className="mx-3 h-px bg-slate-200/80" />
        <LocationField label="Destination" icon="end" places={p.places} value={p.destinationId} onChange={p.onDestination} />
        <button
          type="button"
          onClick={p.onSwap}
          aria-label="Swap origin and destination"
          title="Swap origin and destination"
          className="absolute right-2 top-1/2 grid h-8 w-8 -translate-y-1/2 place-items-center rounded-full bg-white text-navy shadow-float ring-1 ring-slate-100 transition hover:text-primary active:scale-95"
        >
          <ArrowUpDown size={15} />
        </button>
      </div>

      <label className="flex items-center gap-3 rounded-xl bg-canvas px-3 py-2 ring-1 ring-slate-200/70 focus-within:ring-2 focus-within:ring-primary/30">
        <CalendarClock size={15} className="shrink-0 text-slate-500" aria-hidden />
        <span className="text-[13px] text-slate-500">Departure</span>
        <input
          type="datetime-local"
          required
          value={p.departure}
          onChange={(e) => e.target.value && p.onDeparture(e.target.value)}
          className="ml-auto min-w-0 bg-transparent text-right text-[13px] font-medium text-navy outline-none"
        />
      </label>

      <div className="rounded-xl bg-canvas ring-1 ring-slate-200/70">
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className="flex w-full items-center gap-3 px-3 py-2.5 text-left"
        >
          <Car size={15} className="shrink-0 text-slate-500" aria-hidden />
          <span className="min-w-0 flex-1 truncate text-[13px] font-medium text-navy">{vehicleSummary(p.vehicle)}</span>
          <ChevronDown size={16} className={`shrink-0 text-slate-400 transition-transform ${open ? "rotate-180" : ""}`} />
        </button>
        {open && (
          <div className="grid animate-fade-up grid-cols-2 gap-2 px-3 pb-3">
            {(Object.keys(VEHICLE_OPTIONS) as (keyof Vehicle)[]).map((key) => (
              <label key={key} className="min-w-0">
                <span className="mb-1 block text-[11px] font-medium text-slate-500">{FIELD_LABELS[key]}</span>
                <select
                  value={p.vehicle[key]}
                  onChange={(e) => p.onVehicle({ ...p.vehicle, [key]: e.target.value })}
                  className="w-full rounded-lg bg-white px-2 py-1.5 text-[13px] text-navy ring-1 ring-slate-200 outline-none focus:ring-2 focus:ring-primary/40"
                >
                  {VEHICLE_OPTIONS[key].map((o) => (
                    <option key={o} value={o}>
                      {label(o)}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </div>
        )}
      </div>

      {p.blockedReason && (
        <p role="alert" className="rounded-xl bg-red-50 px-3 py-2 text-xs leading-snug text-red-700 ring-1 ring-red-100">
          {p.blockedReason}
        </p>
      )}

      <button
        type="submit"
        disabled={p.busy || !!p.blockedReason}
        className="flex w-full items-center justify-center gap-2 rounded-xl bg-primary px-4 py-2.5 text-[14px] font-semibold text-white shadow-sm transition hover:bg-primary-dark active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-50"
      >
        {p.busy ? <Loader2 size={16} className="animate-spin" /> : <RouteIcon size={16} />}
        {p.busy ? "Analyzing…" : "Analyze route"}
      </button>
    </form>
  );
}
