# SlopeAware

SlopeAware is a research project on winter driving in mountainous areas. It aims to help drivers compare routes by showing where steep grades and sharp turns coincide with forecast snow or freezing temperatures.

The project is in the planning stage. The first milestone is an elevation profile for a single route in Vermont.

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
