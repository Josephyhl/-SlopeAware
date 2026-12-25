import { AttributionControl, type GeoJSONSource, Map as MlMap, type MapLayerMouseEvent, Marker, setWorkerUrl, type StyleSpecification } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import { Crosshair, Layers, Minus, Plus } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { bounds, nearestDistance, pointAt } from "../lib/geo";
import type { LonLat, Route, Segment } from "../types";
import { ATTRIBUTION, type Basemap, OSM_STYLE, loadMinimalStyle } from "./styles";

// Vite moves MapLibre out of its folder, so point it at a bundled copy of its worker.
setWorkerUrl(workerUrl);

export const SEVERITY_COLORS = { low: "#0D9488", moderate: "#F59E0B", high: "#DC2626" };

interface Props {
  route: Route | null;
  segments: Segment[] | null;
  selectedSegment: number | null;
  hoverDistance: number | null;
  focus: { coordinates: LonLat[]; nonce: number } | null;
  padding: { top: number; right: number; bottom: number; left: number };
  attributionBottom: number;
  onHoverDistance: (d: number | null) => void;
  onSelectSegment: (id: number | null) => void;
}

const empty = { type: "FeatureCollection" as const, features: [] };
const lineFeature = (coordinates: LonLat[], properties = {}) => ({
  type: "Feature" as const,
  geometry: { type: "LineString" as const, coordinates },
  properties,
});

function markerElement(kind: "start" | "end") {
  const el = document.createElement("div");
  el.className = kind === "start" ? "marker-start" : "marker-end";
  el.setAttribute("aria-label", kind === "start" ? "Start" : "Destination");
  return el;
}

export default function RouteMap(props: Props) {
  const { route, segments, selectedSegment, hoverDistance, focus } = props;
  const container = useRef<HTMLDivElement>(null);
  const map = useRef<MlMap | null>(null);
  const markers = useRef<Marker[]>([]);
  const latest = useRef(props);
  latest.current = props;
  const [basemap, setBasemap] = useState<Basemap>("minimal");
  const [styleError, setStyleError] = useState<string | null>(null);
  const [ready, setReady] = useState(false);

  const routeData = useCallback(() => {
    const r = latest.current.route;
    return r ? { type: "FeatureCollection" as const, features: [lineFeature(r.coordinates)] } : empty;
  }, []);
  const segmentData = useCallback(() => {
    const s = latest.current.segments;
    return s
      ? {
          type: "FeatureCollection" as const,
          features: s.map((seg) => lineFeature(seg.coordinates, { id: seg.id, severity: seg.severity })),
        }
      : empty;
  }, []);

  const addLayers = useCallback(
    (m: MlMap) => {
      m.addSource("route", { type: "geojson", data: routeData() });
      m.addSource("segments", { type: "geojson", data: segmentData() });
      m.addSource("cursor", { type: "geojson", data: empty });
      m.addLayer({ id: "route-casing", type: "line", source: "route", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#ffffff", "line-width": ["interpolate", ["linear"], ["zoom"], 10, 7, 16, 13] } });
      m.addLayer({ id: "route-line", type: "line", source: "route", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#2563EB", "line-width": ["interpolate", ["linear"], ["zoom"], 10, 4, 16, 8] } });
      m.addLayer({
        id: "segments",
        type: "line",
        source: "segments",
        layout: { "line-join": "round", "line-cap": "butt" },
        paint: {
          "line-color": ["match", ["get", "severity"], "high", SEVERITY_COLORS.high, "moderate", SEVERITY_COLORS.moderate, SEVERITY_COLORS.low],
          "line-width": ["interpolate", ["linear"], ["zoom"], 10, 4, 16, 8],
        },
      });
      m.addLayer({ id: "segment-selected", type: "line", source: "segments", filter: ["==", ["get", "id"], -1], layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#123B68", "line-width": ["interpolate", ["linear"], ["zoom"], 10, 9, 16, 15], "line-opacity": 0.35 } }, "segments");
      m.addLayer({ id: "cursor", type: "circle", source: "cursor", paint: { "circle-radius": 6, "circle-color": "#ffffff", "circle-stroke-color": "#123B68", "circle-stroke-width": 3 } });
      const sel = latest.current.selectedSegment;
      m.setFilter("segment-selected", ["==", ["get", "id"], sel ?? -1]);
    },
    [routeData, segmentData],
  );

  const fit = useCallback((animate = true) => {
    const m = map.current;
    const r = latest.current.route;
    if (!m || !r) return;
    m.fitBounds(bounds(r.coordinates), { padding: latest.current.padding, duration: animate ? 700 : 0, maxZoom: 15 });
  }, []);

  useEffect(() => {
    if (!container.current) return;
    const m = new MlMap({
      container: container.current,
      style: { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#f3f2ee" } }] },
      center: [-72.736, 44.498],
      zoom: 11.5,
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
    });
    m.addControl(new AttributionControl({ compact: true, customAttribution: ATTRIBUTION }), "bottom-right");
    m.touchZoomRotate.disableRotation();
    map.current = m;
    m.on("style.load", () => {
      if (!m.getSource("route")) addLayers(m);
      setReady(true);
    });
    // Keep the route framed until the user moves the map, since the canvas can resize after load.
    let moved = false;
    m.on("dragstart", () => (moved = true));
    m.on("zoomstart", (e) => {
      if (e.originalEvent) moved = true;
    });
    m.on("resize", () => !moved && fit(false));
    m.once("load", () => fit(false));
    // OSM attribution guidelines allow collapsing it after five seconds; phones need the room.
    const collapse = setTimeout(() => {
      if (window.innerWidth < 768) m.getContainer().querySelector(".maplibregl-ctrl-attrib")?.classList.remove("maplibregl-compact-show");
    }, 5000);

    const hoverTargets = ["route-line", "segments"];
    const onMove = (e: MapLayerMouseEvent) => {
      const r = latest.current.route;
      if (!r) return;
      m.getCanvas().style.cursor = latest.current.segments ? "pointer" : "";
      latest.current.onHoverDistance(nearestDistance(r.coordinates, r.distanceAlongM, [e.lngLat.lng, e.lngLat.lat]));
    };
    const onLeave = () => {
      m.getCanvas().style.cursor = "";
      latest.current.onHoverDistance(null);
    };
    for (const id of hoverTargets) {
      m.on("mousemove", id, onMove);
      m.on("mouseleave", id, onLeave);
    }
    m.on("click", "segments", (e: MapLayerMouseEvent) => {
      const id = e.features?.[0]?.properties?.id;
      latest.current.onSelectSegment(typeof id === "number" ? id : null);
    });
    return () => {
      clearTimeout(collapse);
      m.remove();
    };
  }, [addLayers, fit]);

  useEffect(() => {
    const m = map.current;
    if (!m) return;
    const controller = new AbortController();
    setStyleError(null);
    const apply = (style: StyleSpecification) => {
      setReady(false);
      m.setStyle(style, { diff: false });
    };
    if (basemap === "osm") apply(OSM_STYLE);
    else
      loadMinimalStyle(controller.signal)
        .then(apply)
        .catch((error: Error) => {
          if (controller.signal.aborted) return;
          setStyleError("The minimal basemap could not load, so the OpenStreetMap layer is shown instead.");
          console.warn(error);
          setBasemap("osm");
        });
    return () => controller.abort();
  }, [basemap]);

  useEffect(() => {
    const m = map.current;
    if (!m || !ready) return;
    (m.getSource("route") as GeoJSONSource | undefined)?.setData(routeData());
    for (const marker of markers.current) marker.remove();
    markers.current = [];
    if (route) {
      markers.current = [
        new Marker({ element: markerElement("start") }).setLngLat(route.coordinates[0]).addTo(m),
        new Marker({ element: markerElement("end"), anchor: "bottom" }).setLngLat(route.coordinates[route.coordinates.length - 1]).addTo(m),
      ];
    }
  }, [route, ready, routeData]);

  useEffect(() => {
    if (route) fit(false);
  }, [route, fit]);

  useEffect(() => {
    if (!focus) return;
    // Leave room for the segment card that opens beside the map controls.
    const pad = latest.current.padding;
    const room = window.innerWidth >= 768 ? { right: pad.right + 300 } : { top: pad.top + 280 };
    map.current?.fitBounds(bounds(focus.coordinates), { padding: { ...pad, ...room }, maxZoom: 15, duration: 600 });
  }, [focus]);

  useEffect(() => {
    const m = map.current;
    if (!m || !ready) return;
    (m.getSource("segments") as GeoJSONSource | undefined)?.setData(segmentData());
  }, [segments, ready, segmentData]);

  useEffect(() => {
    const m = map.current;
    if (!m || !ready || !m.getLayer("segment-selected")) return;
    m.setFilter("segment-selected", ["==", ["get", "id"], selectedSegment ?? -1]);
  }, [selectedSegment, ready]);

  useEffect(() => {
    const m = map.current;
    if (!m || !ready) return;
    const source = m.getSource("cursor") as GeoJSONSource | undefined;
    if (!source) return;
    source.setData(
      route && hoverDistance !== null
        ? { type: "Feature", geometry: { type: "Point", coordinates: pointAt(route.coordinates, route.distanceAlongM, hoverDistance) }, properties: {} }
        : empty,
    );
  }, [hoverDistance, route, ready]);

  return (
    <div className="absolute inset-0" style={{ "--attrib-bottom": `${props.attributionBottom}px` } as React.CSSProperties}>
      <div ref={container} style={{ position: "absolute", inset: 0 }} data-testid="map" />
      <div className="pointer-events-none absolute right-3 top-3 flex flex-col gap-2 md:right-4 md:top-4">
        <div className="pointer-events-auto flex flex-col overflow-hidden rounded-xl bg-white shadow-float">
          <MapButton label="Zoom in" onClick={() => map.current?.zoomIn()}><Plus size={18} /></MapButton>
          <div className="h-px bg-slate-100" />
          <MapButton label="Zoom out" onClick={() => map.current?.zoomOut()}><Minus size={18} /></MapButton>
        </div>
        <div className="pointer-events-auto overflow-hidden rounded-xl bg-white shadow-float">
          <MapButton label="Recenter on route" onClick={() => fit()} disabled={!route}><Crosshair size={18} /></MapButton>
        </div>
        <div className="pointer-events-auto overflow-hidden rounded-xl bg-white shadow-float">
          <MapButton
            label={basemap === "minimal" ? "Switch to OpenStreetMap standard" : "Switch to minimal basemap"}
            onClick={() => setBasemap(basemap === "minimal" ? "osm" : "minimal")}
            active={basemap === "osm"}
          >
            <Layers size={18} />
          </MapButton>
        </div>
      </div>
      {styleError && (
        <div role="status" className="absolute left-1/2 top-3 -translate-x-1/2 rounded-full bg-white px-4 py-2 text-xs text-slate-600 shadow-float">
          {styleError}
        </div>
      )}
    </div>
  );
}

function MapButton(props: { label: string; onClick: () => void; disabled?: boolean; active?: boolean; children: React.ReactNode }) {
  return (
    <button
      type="button"
      title={props.label}
      aria-label={props.label}
      aria-pressed={props.active}
      disabled={props.disabled}
      onClick={props.onClick}
      className={`grid h-10 w-10 place-items-center text-navy transition-colors hover:bg-ice disabled:opacity-40 ${props.active ? "bg-ice text-primary" : ""}`}
    >
      {props.children}
    </button>
  );
}
