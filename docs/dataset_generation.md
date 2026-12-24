# Phase 7A synthetic dataset generation

The pilot contains simulated responses conditional on the [Phase 6C assumptions](accessibility_targets.md).
The labels have no calibration against travel outcomes or crashes. No model, scaler, imputer,
encoder or feature selector is fitted here.

## Running the pipeline

From the repository root, activate the editable installation with `source .venv/bin/activate`.
The following commands use the pilot settings.

```sh
python scripts/generate_dataset.py --config configs/dataset_pilot.json --benchmark
python scripts/generate_dataset.py --config configs/dataset_pilot.json --resume
python scripts/validate_dataset.py --dataset data/datasets/pilot_v1
python scripts/analyze_dataset.py --dataset data/datasets/pilot_v1
```

On a fresh output directory, omit `--benchmark` to use the preset's two workers, or supply
`--workers 4` or `--workers 1` for an explicit process count. The serial path uses no pool.
An existing manifest requires `--resume`. Add `--retry-failed` to repeat errors as well.
Use a new name and output directory for a new research design. The medium and full JSON
presets are plans only. They use the same five configurations per road and 2,000 trials
per configuration with 2,000 and 20,000 roads respectively.

## Planning and split isolation

The pilot allocates 200 base roads and 1,000 scenarios before computing any label.
SeedSequence derives stable integer seeds from base 42, road index, stream and within-road
index. Streams 1–3 govern geometry, elevation and material details. Streams 4–7 govern
weather, maintenance, vehicle and Monte Carlo. Separate seeded permutations allocate
families and split parent roads. The category selector and subsequent generator for a
given history use that history's recorded seed. Reproduce the supplied JSON key order
when using these weighted sampling tables. The plan checksum catches reordered choices.

Each road is its own parent. Future variants must inherit the parent before assignment.
Sorted parents receive a seeded permutation with rounded cumulative 70/15/15% boundaries.
All five rows inherit the split. Identifiers and hashes of sampled geometry coordinates
and weather content are checked across splits. Geometry hashes round distances and XY
to eight decimal places. Weather hashes cover timestamps, precipitation types and the
numeric observation arrays. Exact repeated scenario detection additionally checks elevation,
road attributes, actions, vehicle and speed. Fingerprints cannot detect every unrelated
near-duplicate. There is no target-conditioned rejection or split adjustment.

Planning writes the configuration, versioned manifest, full scenario specification, schema
and splits before the first Monte Carlo call. Each scenario references deterministic
generator choices and seeds. Weather content hashes and resolved action times are recorded
during execution. The same base arrays serve all scenarios on a road. The validation pass
independently regenerates the sampling plan to check reproducibility.

## Synthetic design

The weights in [the pilot preset](../configs/dataset_pilot.json) specify research coverage.
They are unrelated to observed prevalence. Families for design, elevation, horizontal
geometry and surface are allocated by largest remainder and shuffled. Other choices use
weighted categorical draws after filtering the allowed options. Ranges below describe
the pilot. All physical calculations come from the previous phases.

- **Design.** 140 diverse, 40 challenging and 20 stress roads yield 700, 200 and 100
  scenarios. Challenge rows use snowy histories and speeds of 25–40 km/h. Stress roads
  sample unsupported materials plus asphalt with weight two. Their first case uses partial
  weather, their second unknown maintenance, and their third winter tires with chains.
  Unsupported cases remain in their original split. The group is assigned before surface
  reconstruction. A planned ordinary scenario can still be unresolved.
- **Terrain.** Length is uniform from 200 to 2,000 m, rounded to millimeters. Use 5 m
  sampling with generator breakpoints. Grade magnitudes are uniform over 1–20%,
  restricted to 10–20% for isolated or sustained climbs. Mixed profiles use the existing
  signed ±20% generator. Flat, rolling and constant uphill families have weight two,
  other families weight one. Straight geometry has weight three, gentle and sharp bends
  weight two, others weight one. Circular radii are uniform over 15–500 m with a 50 m
  ceiling for sharp bends and hairpins and an 80 m floor for gentle curves. Phase 3
  supplies angles and winding geometry. Turn direction is equiprobable. Reject bends
  that do not fit, intersecting lines and duplicate geometry. Record reasons and retries
  with a 100-attempt limit. Sample zero through four stops uniformly, with locations
  inside the first and last meter boundaries.
- **Road attributes.** The main material weights are asphalt 65, gravel 4, dirt 2,
  asphalt then gravel 10, asphalt then dirt 9. The boundary is uniform at 65–93% of
  length. Public width is uniform from 4 to 8 m, private width 3 m. Dirt and final
  mixed sections are private. Asphalt approaches may be plowed while the final
  driveway remains unplowed. No friction aliasing is used.
- **Weather.** Each row has a separate 48-hour hourly history ending at the same UTC
  cutoff. Light snow has weight four, heavy snow three, clear cold and prolonged snow
  two, other families one. The main group excludes partially unknown weather. Challenge
  and non-asphalt main roads use the five cold snowfall families. Event intensity is
  0.65–1.30 times the family rate. Ordinary duration is 2–6 h, prolonged 15–29 h, and
  intermittent four events of 1–3 h each. Events end 1–4 h before the end of the
  history or first half for rain-then-freeze and snow-then-warming. Baseline temperature
  varies ±1 °C from the preset. Daily amplitude varies 1–2.5 °C for cold snow and
  3–5 °C otherwise. Transition time varies 1–5 h with an 8–13 °C change. Wind uses
  10–20 m/s for windy storms, otherwise 1 m/s to a ceiling sampled from 3–9 m/s.
  Peak solar radiation varies 150–550 W/m². These stylized histories can create
  mixed states, especially after melt and refreeze.
- **Maintenance.** Confirmed absence has weight three. Before, during, after and
  multiple actions each have weight one. Unknown history is reserved for stress tests.
  Times are one hour before the first event, midway through the event envelope and
  half an hour after the last event. The midpoint can fall between intermittent pulses.
  Clear histories use a nominal window 8–2 h before cutoff. Multiple uses all three
  times. Salting and sanding coincide with scheduled plowing with respective independent
  design frequencies 0.25 and 0.20. Reports distinguish 24-hour flags from action ages.
  Public policy is regular municipal service. Private policy is on request with the
  winter maintenance flag off in the no-action scenario. Unknown actions receive no
  assumed probability and no reconstructed initial state.
- **Surface.** Reconstruct [Phase 5B](surface_model.md) using only weather and resolved
  observations through the cutoff. Initialize known sections dry at the initial observed
  temperature, use a 10-minute step and disable hourly compaction for this experiment.
  Other parameters retain Phase 5B defaults. These pre-draw estimates are reproducible
  from scenario inputs. The feature table never receives sampled physical states.
- **Vehicle.** Uniform draws over six categories, four drivetrains, two transmissions,
  five tires and eight experimental speeds from 5 through 40 km/h. Exclude summer
  tires on unpaved main routes. Outside stress tests, devices are sampled only on
  asphalt in cold snow. Weights for none, chains and socks are 18, 1 and 1.
  Device controls use all-season tires on the main routes. Vehicle mass and clearance
  come from configurable Phase 6B presets for simulation only.
- **Labels.** Use the [Phase 6A registry](friction_model.md) in synthetic mode without
  substituting unsupported coefficients. Phase 6B.1 background rolling is 0.012 with
  the [depth model](snow_resistance.md) and underbody coefficient 0.10. Alternatives
  include effective rolling alone and background rolling with added resistance disabled.
  Phase 6C uses the combined uncertainty group, shared tire percentiles and route-wide
  resistance and utilization draws. Monte Carlo batches contain 128 trials. The
  label quality policy is defined in [dataset_schema.md](dataset_schema.md).

## Execution and recovery

Importable road workers run under the spawn start method. Thread budgets for common
numerical libraries are set to one before children import NumPy. Each worker consumes
a road and its planned scenarios in the current batch. Only summaries return to the
parent. The coordinator retains the plan, base roads and compact results in memory,
so its memory grows with dataset size. The medium and full sizes have not been profiled.

The coordinator writes a checksummed JSON result batch by atomic replacement, then updates
the checkpoint. The default is 25 configurations and one checkpoint per batch. A longer
checkpoint interval delays progress display on disk only. On resume, validated batches
are authoritative even if the progress file is stale. Batch checksum, configuration
fingerprint, membership and unique identifiers are checked. Missing or invalid work is
rescheduled. A failed row retains its error and can be retried without recomputing its
successful neighbors. The manifest checks the feature schema, simulation version,
sampling plan and split assignments. Execution-only settings may change. Run only one
coordinator against a given directory at a time.

The benchmark compares the first scenario on each of up to 20 distinct planned roads
using one, two and four workers where available. It includes pool startup and checks
feature and target agreement. Its repetitions use the same pilot IDs and do not add rows.
The fastest measured count is selected. The pilot wall timer includes planning, generation,
batch and CSV writes, and validation, excluding this separate benchmark and later plots.
Worker elapsed times measure individual scenario processing, so their median differs from
wall time divided by scenario count. RSS values are per-process high-water marks, not
simultaneous aggregate RAM. Larger timing estimates assume the measured throughput
continues and exclude later training. Hardware, process startup, memory and I/O can
change that extrapolation.

## Phase 7A.1 pilot

Use the existing environment from the repository root. The generation command
below is for a fresh destination. Append `--resume` for the existing pilot.

```sh
source .venv/bin/activate
python scripts/generate_dataset.py --config configs/dataset_pilot_v2.json --workers 4
python scripts/validate_dataset.py --dataset data/datasets/pilot_v2
python scripts/analyze_dataset.py --dataset data/datasets/pilot_v2
python scripts/pilot_v2_ablation.py
```

The [preset](../configs/dataset_pilot_v2.json) fixes seed 2027, 400 roads,
five configurations per road, 2,000 trials per configuration, and batches of 25.
The 280 training roads use 45% diverse, 35% boundary, 15% challenge and 5% stress.
The 60 validation and 60 test roads each use 70% diverse, 20% challenge and 10%
stress from the original reference design. Each split has separate allocation
streams. The simulator uses equal synthetic contact weights in every split.
These design frequencies are unrelated to prevalence. Geometry fitting and
uniqueness checks precede labeling. No response is used to accept a scenario.

The first pilot had 127 interior responses among 447 eligible training cases.
The design adds combinations of grade, turning and demand without resampling
on outcomes. Boundary road weights are 3, 3, 2, 2 for uphill, downhill, rolling
and short climbs and 2, 2, 1 for sharp, S and hairpin curves. Nonzero grade
magnitudes span 5–15% with short climbs at least 10%. A one-way slope may lack
the opposite sign. Radius spans 20–80 m with sharp and hairpin caps of 50 m.
Each road has one to four stops. Materials use weights 8, 1, 1 for asphalt,
asphalt with a gravel tail and asphalt with a dirt tail. Private tails receive
no plowing. The other groups retain flat roads and lower demand.

Per boundary road, independently shuffle five equal strata of baseline
temperature (−8 to 2 °C), total snowfall (3–20 cm) and scheduled public plow
age (1–12 hours). Visit each speed from 15 to 35 km/h in 5 km/h steps.
Draw among the original five cold storm schedules. Snowfall is the 48-hour
prescribed total across pulses. At the generator's 10:1 snow ratio each mm of
snow water gives one cm of snowfall. Family names identify schedules, so their
nominal intensities can overlap. Plowing can occur before, during or after
precipitation. The evolving surface has no forced terminal snow depth or
temperature. The original zero hourly compaction setting remains in effect.

### Comparison design

The read-only reference audit recomputes eligibility from counts and coverage.
Only the training subset enters the comparative target analysis. The original
pilot included 294 unresolved mixed rows. Of those, 199 had envelopes without
centers and 95 lacked a component record. The reference audit in sampling_report.json
includes all seven unresolved breakdowns and the full coverage and missingness counts.

The separate experiment in data/experiments/pilot_v2_ablation uses seed 7027,
20 training-only parent indices with five configurations each and 2,000 trials.
Both designs reuse stream keys. Changing inputs changes the physical roads.
Within each design both friction policies use exactly the same planned rows.
The original arm uses the reference proportions and the boundary arm uses
100% boundary scenarios. No generated pilot rows are added. Timings cover
execution with a warmed four-worker pool, excluding planning and output.
Small differences can reflect scheduler noise. The recorded overhead compares
two diagnostic-enabled policies. It excludes the shared cost of candidate lookup.

The sensitivity subset is selected by compartment presence alone. Read
results.json alongside original.csv, boundary.csv and sensitivity.csv.
Comparisons across policies include changes in who is evaluable. The small
sample, clustered roads and different conditional denominators limit attribution.
