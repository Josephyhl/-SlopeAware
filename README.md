# SlopeAware

**Terrain- and weather-aware winter route analysis.** SlopeAware is a research project on winter driving in mountainous areas. It helps compare routes by showing where steep grades, sharp curves and stops coincide with snow, ice and freezing temperatures, and how likely a given vehicle is to hit a traction, braking, cornering or hill-start limit.

![SlopeAware route planner: a winter route near Stowe, Vermont, colored by simulated difficulty, with an elevation profile and the simulated exceedance estimate](frontend/screenshots/desktop-analysis.jpg)

### Highlights

- **Physics-based Monte Carlo simulator.** It covers synthetic road geometry and terrain, a weather time series, a mass- and energy-conserving road surface model (snow, ice, slush, plowing, salting), directional tire–road friction and simplified vehicle dynamics. It has been run for 20 million trials.
- **ML surrogate, research model v1.0.** An XGBoost model trained on the 30,000-configuration `large_v1` dataset predicts a route's exceedance rate in about 2 ms instead of the simulator's 140 ms. On a held-out test split grouped by road, it scores **R² 0.981 and MAE 0.024** ([model card](docs/model_card_v1.md)).
- **Real routes.** Geocoding with Nominatim, routing with OSRM and Folium maps, built on OpenStreetMap data.
- **Map-first web UI.** React, TypeScript and MapLibre, with a route profile, segment details and vehicle comparison ([frontend](frontend/README.md)).

**Python** · scikit-learn · XGBoost · pandas · GeoPandas · Shapely · rasterio · **TypeScript** · React · MapLibre GL · Vite

> The model approximates a synthetic simulator whose parameters come from published ranges. It has not been validated against real-world driving outcomes and is not safety advice. See [Limitations](#limitations).

## The last mile

Imagine booking a cabin near a ski resort. Two routes take about the same time. One follows a valley and ends with a short, steep climb. The other gains elevation gradually. If snow is forecast around check-in, where do the routes differ most?

SlopeAware will show those differences on a map and an elevation profile. Selecting a road segment will reveal its grade, length, direction of travel, and forecast conditions at the estimated arrival time.

If a listing only shows an approximate location, the analysis will cover nearby approach roads. The final driveway will remain unassessed until its location and road geometry are known.

## First milestone

Start with one route and make the terrain calculations easy to inspect.

1. Load an ordered sequence of coordinates along the road.
2. Sample elevation at regular intervals and record the source and resolution.
3. Calculate signed grade over a fixed distance along the route.
4. Plot elevation against distance and highlight the steepest sustained climb and descent.

Grade is the change in elevation divided by horizontal distance along the road, expressed as a percentage. A 10 m rise over 100 m gives a grade of +10%. Traveling the same segment in reverse gives −10%.

The first tests will cover flat roads, constant slopes, reversed routes, duplicate coordinates, and missing elevation samples.

## Research question

Does adding road grade and curvature to weather data improve predictions of winter travel disruption?

The planned evaluation will compare a weather-only baseline with a model that also uses terrain features. Both will be tested on the same roads and storms, with entire storms held out for evaluation. A prerequisite is finding independent records of disruptions with reliable locations and timestamps.

## Real routes

`slopeaware.maps` geocodes with Nominatim, routes with OSRM and draws the result with Folium. Routes keep OSRM's full geometry and snapped endpoints alongside an independent WGS84 geodesic length, and can be resampled (5 m by default) or converted to a local `RoadGeometry`. No elevation or road attributes are added.

```sh
python scripts/demo_real_route.py
python scripts/demo_real_route.py --origin "lat,lon or address" --destination "lat,lon or address" --name my_route
```

The defaults use the public servers, whose usage policies allow at most one request per second with an identifying User-Agent, require local caching and forbid bulk or autocomplete use: [Nominatim](https://operations.osmfoundation.org/policies/nominatim/), [OSRM (FOSSGIS)](https://routing.openstreetmap.de/about.html). The client enforces the rate limit and caches responses in `data/raw/api_cache`; use `--nominatim-url` and `--osrm-url` for your own instances. The map basemap is OpenFreeMap's vector Positron style with the standard OpenStreetMap layer as a toggle. Map and route data © OpenStreetMap contributors, ODbL.

## Limitations

Forecasts alone cannot establish whether a road is icy, plowed, or passable. Terrain data can also misrepresent the driving surface on bridges and in tunnels. Any future estimates should be used for trip planning alongside current road reports and local advisories.

## Development Setup

From the repository root with Python 3.12 installed, run the following commands on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --dry-run -e '.[dev]'
python -m pip install -e '.[dev]'
python -m pip check
python -m pytest
ruff check .
ruff format --check .
```
