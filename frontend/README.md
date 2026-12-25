# SlopeAware frontend

A map-first winter route planner built with React, TypeScript, Vite, Tailwind CSS, MapLibre GL JS,
Recharts and Lucide. It runs entirely in demo mode: no backend is required.

```sh
cd frontend
npm ci
npm run dev        # http://localhost:5173
npm test           # Vitest
npm run typecheck
npm run build      # production bundle in dist/
npm run preview    # serve the production bundle
```

Node 24 and npm 11 were used. The map loads OpenFreeMap tiles and fonts from the network.

## What is real

`src/data/stowe_route.json` is the Phase 9A export (`data/raw/stowe_route.geojson`): the OSRM
driving route from the Stowe Visitor Information Center to the Mansfield Base Area parking, with
its requested and snapped endpoints, OSRM distance (12,337.5 m) and duration (1,056.9 s). Route
and map data © OpenStreetMap contributors, ODbL.

## What is simulated

Elevation, grade, weather, snow and ice coverage, road material, plowing and the exceedance
estimate come from deterministic fixtures in `src/services/demo.ts`. The UI labels each of these
as simulated. The estimate is a hand-written formula, not the frozen v1.0 model; even that model
only approximates the share of synthetic simulator trials exceeding a vehicle limit, and is not a
crash probability or safety advice.

## Replacing the demo services

`src/services/types.ts` defines `RouteService`, `TerrainService`, `SurfaceService` and
`EstimateService`. A FastAPI client implementing the same interfaces can be passed to `<App>` in
`src/main.tsx` instead of `createDemoServices()`; nothing else needs to change. In demo mode the
location fields only offer the two Phase 9A places and refuse other text instead of pretending to
geocode it.

## Layout

- `src/App.tsx`: layout, state and the desktop/mobile switch
- `src/map/`: MapLibre map, Golfler-style Positron recolouring, OSM raster fallback
- `src/components/`: planner, analysis, profile chart, vehicle comparison, data sources
- `src/services/`: service interfaces, demo fixtures and route analysis
- `screenshots/`: desktop and mobile captures of the finished UI
