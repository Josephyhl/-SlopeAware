import type { StyleSpecification } from "maplibre-gl";

export const POSITRON_URL = "https://tiles.openfreemap.org/styles/positron";

// Positron and the OSM raster source carry their own data attribution; routing is added here.
export const ATTRIBUTION = 'Routing <a href="https://project-osrm.org/" target="_blank">OSRM</a>';

// Same recolouring as the Golfler map: a soft, Apple Maps–like Positron with less detail.
const COLORS: Record<string, Record<string, unknown>> = {
  background: { "background-color": "#f3f2ee" },
  water: { "fill-color": "#aad3ef" },
  waterway: { "line-color": "#aad3ef" },
  park: { "fill-color": "#d3eac8", "fill-opacity": 1 },
  landcover_wood: { "fill-color": "#d3eac8", "fill-opacity": 0.7 },
  "aeroway-area": { "fill-color": "#e7e5e1" },
  highway_minor: { "line-color": "#ffffff" },
  highway_major_casing: { "line-color": "#e2ded6" },
  highway_major_inner: { "line-color": "#ffffff" },
  highway_major_subtle: { "line-color": "#ffffff" },
  highway_motorway_casing: { "line-color": "#efcf7a" },
  highway_motorway_inner: { "line-color": "#fde7a6" },
  highway_motorway_subtle: { "line-color": "#fde7a6" },
  highway_motorway_bridge_casing: { "line-color": "#efcf7a" },
  highway_motorway_bridge_inner: { "line-color": "#fde7a6" },
};
const HIDDEN =
  /^(building|landuse_residential|highway_path|railway|road_pier|road_area_pier|boundary_3|boundary_disputed|highway-name-path|highway-name-minor|highway-shield|road_shield|waterway_line_label|label_other|label_village|tunnel_)/;

export function simplifyStyle(style: StyleSpecification): StyleSpecification {
  const layers = style.layers
    .filter((layer) => layer.type !== "raster" && !HIDDEN.test(layer.id))
    .map((layer) =>
      COLORS[layer.id] && "paint" in layer
        ? ({ ...layer, paint: { ...(layer.paint ?? {}), ...COLORS[layer.id] } } as typeof layer)
        : layer,
    );
  const sources = { ...style.sources };
  delete sources.ne2_shaded;
  return { ...style, layers, sources };
}

export async function loadMinimalStyle(signal?: AbortSignal): Promise<StyleSpecification> {
  const response = await fetch(POSITRON_URL, { signal });
  if (!response.ok) throw new Error(`Basemap style returned HTTP ${response.status}`);
  return simplifyStyle((await response.json()) as StyleSpecification);
}

export const OSM_STYLE: StyleSpecification = {
  version: 8,
  sources: {
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 19,
      attribution: '© <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors',
    },
  },
  layers: [{ id: "osm", type: "raster", source: "osm" }],
};

export type Basemap = "minimal" | "osm";
