import { MapPin } from "lucide-react";
import { useEffect, useId, useState } from "react";
import type { Place } from "../types";

interface Props {
  label: string;
  icon: "start" | "end";
  places: Place[];
  value: string | null;
  onChange: (id: string | null) => void;
}

/** Picks from the places the route service knows. It never pretends to geocode free text. */
export default function LocationField({ label, icon, places, value, onChange }: Props) {
  const selected = places.find((p) => p.id === value);
  const [text, setText] = useState(selected?.name ?? "");
  const [open, setOpen] = useState(false);
  const listId = useId();

  useEffect(() => {
    if (selected) setText(selected.name);
  }, [selected]);

  const query = text.trim().toLowerCase();
  const matches = places.filter(
    (p) => !query || p.id === value || `${p.name} ${p.detail}`.toLowerCase().includes(query),
  );
  const unmatched = !selected && query.length > 0;

  const choose = (p: Place) => {
    onChange(p.id);
    setText(p.name);
    setOpen(false);
  };

  return (
    <div className={`relative ${open ? "z-40" : ""}`}>
      <label className="flex items-center gap-3 rounded-xl px-3 py-2 focus-within:bg-white focus-within:ring-2 focus-within:ring-primary/30">
        {icon === "start" ? (
          <span className="h-3 w-3 shrink-0 rounded-full border-[3px] border-primary bg-white" aria-hidden />
        ) : (
          <MapPin size={14} className="shrink-0 text-navy" aria-hidden />
        )}
        <span className="sr-only">{label}</span>
        <input
          role="combobox"
          aria-expanded={open}
          aria-controls={listId}
          aria-invalid={unmatched}
          className="w-full min-w-0 bg-transparent text-[14px] text-navy outline-none placeholder:text-slate-400"
          placeholder={label}
          value={text}
          onFocus={(e) => {
            e.target.select();
            setOpen(true);
          }}
          onBlur={() => setTimeout(() => setOpen(false), 120)}
          onChange={(e) => {
            setText(e.target.value);
            setOpen(true);
            const exact = places.find((p) => p.name.toLowerCase() === e.target.value.trim().toLowerCase());
            onChange(exact?.id ?? null);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && matches[0]) {
              e.preventDefault();
              choose(matches[0]);
            }
            if (e.key === "Escape") setOpen(false);
          }}
        />
      </label>
      {open && (
        <ul id={listId} role="listbox" className="absolute left-0 right-0 top-full z-30 mt-1 overflow-hidden rounded-xl bg-white py-1 shadow-panel ring-1 ring-slate-100">
          {matches.map((p) => (
            <li
              key={p.id}
              role="option"
              aria-selected={p.id === value}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => choose(p)}
              className="cursor-pointer px-3 py-2 hover:bg-ice"
            >
              <div className="text-[13px] font-medium text-navy">{p.name}</div>
              <div className="text-xs text-slate-500">{p.detail}</div>
            </li>
          ))}
          {matches.length === 0 && (
            <li className="px-3 py-2 text-xs text-slate-500">No demo location matches “{text.trim()}”.</li>
          )}
          <li className="border-t border-slate-100 px-3 pt-2 pb-1 text-[11px] leading-snug text-slate-400">
            Demo mode: address search needs the backend. Only the two Phase 9A locations are available.
          </li>
        </ul>
      )}
    </div>
  );
}
