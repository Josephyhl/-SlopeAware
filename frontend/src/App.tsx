import { BarChart3, Database, Navigation } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { AnalysisBody, type AnalysisState, RouteHeader } from "./components/Analysis";
import Compare from "./components/Compare";
import DataSources from "./components/DataSources";
import Planner from "./components/Planner";
import Profile, { type Metric } from "./components/Profile";
import SegmentCard from "./components/SegmentCard";
import { SimBadge } from "./components/ui";
import { useMediaQuery } from "./hooks/useMediaQuery";
import RouteMap from "./map/RouteMap";
import { analyzeRoute } from "./services/analysis";
import type { Services } from "./services/types";
import type { LonLat, Route, Vehicle } from "./types";

type Tab = "plan" | "compare" | "data";
const TABS: { id: Tab; label: string; icon: ReactNode }[] = [
  { id: "plan", label: "Plan", icon: <Navigation size={14} /> },
  { id: "compare", label: "Compare", icon: <BarChart3 size={14} /> },
  { id: "data", label: "Data", icon: <Database size={14} /> },
];

export const DEFAULT_DEPARTURE = "2027-01-16T07:30";
export const DEFAULT_VEHICLE: Vehicle = { vehicleType: "suv", drivetrain: "awd", tireType: "all_season", tractionDevice: "none" };

function Logo() {
  return (
    <div className="flex items-center gap-2">
      <svg viewBox="0 0 32 32" className="h-7 w-7" aria-hidden>
        <rect width="32" height="32" rx="8" fill="#2563EB" />
        <path d="M5 24 L13 12 L18 18 L21 14 L27 24 Z" fill="#fff" />
      </svg>
      <span className="text-[15px] font-semibold tracking-tight text-navy">SlopeAware</span>
    </div>
  );
}

function Nav({ tab, onTab }: { tab: Tab; onTab: (t: Tab) => void }) {
  return (
    <nav aria-label="Sections" className="flex rounded-xl bg-canvas p-0.5 ring-1 ring-slate-200/70">
      {TABS.map((t) => (
        <button
          key={t.id}
          type="button"
          aria-current={tab === t.id ? "page" : undefined}
          onClick={() => onTab(t.id)}
          className={`flex flex-1 items-center justify-center gap-1.5 rounded-[10px] px-3 py-1.5 text-[13px] font-medium transition ${tab === t.id ? "bg-white text-navy shadow-sm" : "text-slate-500 hover:text-navy"}`}
        >
          {t.icon}
          {t.label}
        </button>
      ))}
    </nav>
  );
}

export default function App({ services }: { services: Services }) {
  const places = services.routes.places();
  const desktop = useMediaQuery("(min-width: 768px)");
  const [tab, setTab] = useState<Tab>("plan");
  const [originId, setOriginId] = useState<string | null>(places[0]?.id ?? null);
  const [destinationId, setDestinationId] = useState<string | null>(places[1]?.id ?? null);
  const [departure, setDeparture] = useState(DEFAULT_DEPARTURE);
  const [vehicle, setVehicle] = useState<Vehicle>(DEFAULT_VEHICLE);
  const [route, setRoute] = useState<Route | null>(null);
  const [routeError, setRouteError] = useState<string | null>(null);
  const [routeLoading, setRouteLoading] = useState(true);
  const [state, setState] = useState<AnalysisState>({ status: "idle" });
  const [hoverDistance, setHoverDistance] = useState<number | null>(null);
  const [selectedSegment, setSelectedSegment] = useState<number | null>(null);
  const [focus, setFocus] = useState<{ coordinates: LonLat[]; nonce: number } | null>(null);
  const [metric, setMetric] = useState<Metric>("elevation");
  const [profileOpen, setProfileOpen] = useState(true);
  const [sheetOpen, setSheetOpen] = useState(false);
  const request = useRef(0);

  useEffect(() => {
    setRouteError(null);
    if (!originId || !destinationId) {
      setRoute(null);
      setRouteLoading(false);
      return;
    }
    let cancelled = false;
    setRouteLoading(true);
    services.routes
      .getRoute(originId, destinationId)
      .then((r) => !cancelled && setRoute(r))
      .catch((e: Error) => {
        if (cancelled) return;
        setRoute(null);
        setRouteError(e.message);
      })
      .finally(() => !cancelled && setRouteLoading(false));
    return () => {
      cancelled = true;
    };
  }, [services, originId, destinationId]);

  useEffect(() => {
    request.current++;
    setState({ status: "idle" });
    setSelectedSegment(null);
    setHoverDistance(null);
  }, [route?.id]);

  const analysis = state.status === "ready" ? state.analysis : null;
  const stale = !!analysis && analysis.departure !== departure;

  const analyze = useCallback(() => {
    if (!route) return;
    const id = ++request.current;
    setState({ status: "loading" });
    setSelectedSegment(null);
    analyzeRoute(services, route, departure, vehicle)
      .then((a) => id === request.current && setState({ status: "ready", analysis: a, stale: false }))
      .catch((e: Error) => id === request.current && setState({ status: "error", message: e.message }));
  }, [services, route, departure, vehicle]);

  const changeVehicle = useCallback(
    (v: Vehicle) => {
      setVehicle(v);
      if (!analysis) return;
      const id = ++request.current;
      services.estimates
        .estimate(analysis.features, v)
        .then((estimate) => id === request.current && setState({ status: "ready", analysis: { ...analysis, vehicle: v, estimate }, stale: false }))
        .catch((e: Error) => id === request.current && setState({ status: "error", message: e.message }));
    },
    [services, analysis],
  );

  const swap = () => {
    setOriginId(destinationId);
    setDestinationId(originId);
  };

  const blockedReason = useMemo(() => {
    if (!originId) return "Choose an origin from the list. Demo mode cannot search other addresses.";
    if (!destinationId) return "Choose a destination from the list. Demo mode cannot search other addresses.";
    if (originId === destinationId) return "Origin and destination are the same place.";
    return routeError;
  }, [originId, destinationId, routeError]);

  const segments = analysis && !stale ? analysis.segments : null;
  const selected = segments?.find((s) => s.id === selectedSegment) ?? null;
  const selectFromList = (id: number) => {
    const seg = analysis?.segments.find((s) => s.id === id);
    setSelectedSegment(id);
    if (seg) setFocus({ coordinates: seg.coordinates, nonce: Date.now() });
    if (!desktop) setSheetOpen(false);
  };

  const planContent = (
    <div className="space-y-5">
      <Planner
        places={places}
        originId={originId}
        destinationId={destinationId}
        departure={departure}
        vehicle={vehicle}
        busy={state.status === "loading" || routeLoading}
        blockedReason={blockedReason}
        onOrigin={setOriginId}
        onDestination={setDestinationId}
        onSwap={swap}
        onDeparture={setDeparture}
        onVehicle={changeVehicle}
        onAnalyze={analyze}
      />
      {route && <RouteHeader route={route} />}
      {!desktop && analysis && (
        <div className="h-56 rounded-2xl ring-1 ring-slate-200/80">
          <Profile profile={analysis.profile} segments={segments} selectedSegment={selectedSegment} metric={metric} hoverDistance={hoverDistance} onMetric={setMetric} onHoverDistance={setHoverDistance} />
        </div>
      )}
      {route && <AnalysisBody state={state.status === "ready" ? { ...state, stale } : state} onSelectSegment={selectFromList} onRetry={analyze} />}
    </div>
  );
  const content =
    tab === "plan" ? planContent : tab === "compare" ? <Compare services={services} analysis={stale ? null : analysis} vehicle={vehicle} onVehicle={changeVehicle} /> : <DataSources route={route} />;

  const padding = desktop
    ? { top: 60, right: 80, bottom: profileOpen ? 300 : 110, left: 440 }
    : { top: 80, right: 60, bottom: sheetOpen ? 120 : 310, left: 40 };
  const attributionBottom = desktop ? (profileOpen ? 248 : 62) : 0;

  return (
    <div className="relative h-full w-full overflow-hidden">
      <RouteMap
        route={route}
        segments={segments}
        selectedSegment={selectedSegment}
        hoverDistance={hoverDistance}
        focus={focus}
        padding={padding}
        attributionBottom={attributionBottom}
        onHoverDistance={setHoverDistance}
        onSelectSegment={setSelectedSegment}
      />

      {desktop ? (
        <>
          <aside className="absolute z-10 bottom-4 left-4 top-4 flex w-[396px] flex-col overflow-hidden rounded-3xl bg-white shadow-panel">
            <div className="space-y-3 px-5 pb-3 pt-4">
              <div className="flex items-center justify-between">
                <Logo />
                <SimBadge>Demo mode</SimBadge>
              </div>
              <Nav tab={tab} onTab={setTab} />
            </div>
            <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto px-5 pb-5 pt-1">{content}</div>
          </aside>
          <div className={`absolute z-10 bottom-4 left-[428px] right-4 rounded-2xl bg-white shadow-panel transition-[height] duration-200 ${profileOpen ? "h-[232px]" : "h-[46px]"}`}>
            <Profile
              profile={analysis?.profile ?? null}
              segments={segments}
              selectedSegment={selectedSegment}
              metric={metric}
              hoverDistance={hoverDistance}
              onMetric={setMetric}
              onHoverDistance={setHoverDistance}
              loading={state.status === "loading"}
              collapsible={{ open: profileOpen, onToggle: () => setProfileOpen(!profileOpen) }}
            />
          </div>
          {selected && (
            <div className="absolute z-20 right-[72px] top-4">
              <SegmentCard segment={selected} onClose={() => setSelectedSegment(null)} />
            </div>
          )}
        </>
      ) : (
        <>
          <div className="absolute z-10 left-3 top-3 flex items-center gap-2 rounded-2xl bg-white/95 px-3 py-2 shadow-float backdrop-blur">
            <Logo />
            <SimBadge>Demo</SimBadge>
          </div>
          {selected && (
            <div className="absolute z-20 left-3 top-16">
              <SegmentCard segment={selected} onClose={() => setSelectedSegment(null)} />
            </div>
          )}
          <section
            aria-label="Route panel"
            className={`absolute z-20 inset-x-0 bottom-0 flex flex-col rounded-t-3xl bg-white shadow-panel transition-[height] duration-300 ${sheetOpen ? "h-[86%]" : "h-[300px]"}`}
          >
            <button type="button" onClick={() => setSheetOpen(!sheetOpen)} aria-expanded={sheetOpen} aria-label={sheetOpen ? "Collapse panel" : "Expand panel"} className="flex justify-center pb-1 pt-2.5">
              <span className="h-1.5 w-10 rounded-full bg-slate-300" />
            </button>
            <div className="px-4 pb-3">
              <Nav
                tab={tab}
                onTab={(t) => {
                  setTab(t);
                  setSheetOpen(true);
                }}
              />
            </div>
            <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto px-4 pb-[max(1rem,env(safe-area-inset-bottom))]">{content}</div>
          </section>
        </>
      )}
    </div>
  );
}
