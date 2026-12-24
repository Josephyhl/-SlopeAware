# Tire and surface friction experiments

Phase 6A provides dimensionless, single-direction peak scenarios for controlled
experiments. No coefficient in the bundled registry is calibrated. These values
cannot establish stopping distances, accessibility or safe operating conditions.

## What the experiments measure

Traction is the positive longitudinal force peak divided by normal load. Braking
uses the magnitude of the negative longitudinal peak. Lateral friction refers to
the maximum lateral force magnitude in a separate cornering test. Peaks can occur
at different slips or angles and cannot be assumed simultaneously available.
Sliding or locked-wheel measurements describe a different operating point.
Vehicle deceleration integrates effects of the vehicle, controls and test window.
A relative index compares against a reference under a particular protocol.

The following sources informed model structure and limits. No reported rank,
braking distance, test average or sliding value was converted into a peak.

| Material consulted | Experimental context and interpretation |
|---|---|
| [VTI 1183](https://vti.diva-portal.org/smash/get/diva2%3A1806748/FULLTEXT01.pdf), summary and methods | Fourteen all-season products and comparison tires. Vehicle braking on packed snow and ice used 25 to 5 km/h for analysis. Dry and wet asphalt used 80 to 10 km/h. Within-group variation limits category inference. |
| [VTI 875](https://vti.diva-portal.org/smash/get/diva2:878116/FULLTEXT01.pdf), summary and methods | Studded and two studless winter groups on smooth ice and packed snow. The 77-tire equipment program and 42-tire vehicle subset have different endpoints. Integrated braking at 5–40% slip, lateral response over 1–10 degrees, response at 20 degrees and locked-wheel stability are distinct. |
| [CRREL winter cornering tests, SAE 2006-01-1627](https://saemobilus.sae.org/papers/tire-cornering-force-test-method-winter-surfaces-2006-01-1627), abstract | Towed steering sweeps on ice, packed snow and undisturbed snow. Loose snow depths were 5–23 cm. The measured lateral response does not specify generic longitudinal peaks. |
| [Hsu, Stanford dissertation](https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/2009_thesis_hsu_estimation_control_of_lateral_tire_forces_0.pdf#page=121), chapter 4 | Vehicle maneuvers on pavement and loose gravel over asphalt include ramp steering at 8 m/s. This substrate and test vehicle cannot characterize every gravel road. |
| [Experimental investigation of tire performance on slush](https://publikationen.bibliothek.kit.edu/en/1000129857), abstract | Traction, braking and cornering were studied. Changing the amount of snow-water versus crushed-ice-water mixture produced opposite traction trends. A single depth penalty is unsupported. |
| [Rubber-ice friction](https://link.springer.com/article/10.1007/s40544-022-0715-5), abstract | Sliding rubber blocks on ice from −38 to −2 °C and 3 µm/s to 1 cm/s. Temperature and speed matter in this apparatus. The experiment supplies no rolling tire category curve. |
| [ÖAMTC traction devices, 2021](https://www.oeamtc.at/tests/reifentest/schneekettentest/) | Chains and textile alternatives on 225/50 R17 tires included starting pull on snow and durability testing. Product ratings cannot establish absolute directional peaks on every surface. |

## Registry and selection

[parameters.py](../src/slopeaware/friction/parameters.py) is the human-readable
source of all 147 directional rows. Each tuple lists traction, braking and lateral,
in that order. Each number is a hypothetical central value. The 0.70 and 1.30
factors define deliberately broad development bounds. They have no statistical
coverage interpretation. There are no derived experimental coefficients.

| Material and device | Conditions | Tire groups | Directional rows |
|---|---|---|---:|
| Asphalt, none | Dry, wet, fresh snow, packed snow, ice, slush | All five known categories | 90 |
| Gravel, none | Dry, wet, ice | All-season | 9 |
| Gravel, none | Fresh snow | All-season, all-weather, winter, studded winter | 12 |
| Dirt, none | Fresh snow | Same four groups | 12 |
| Asphalt, chains | Fresh snow, packed snow, ice, slush | All-season | 12 |
| Asphalt, socks | Fresh snow, packed snow, ice, slush | All-season | 12 |

All Phase 4 materials can be specified. Concrete, paving stones, compacted,
fine gravel, ground and sand have no bundled rows. Unknown material, unknown tire,
unknown device or unobserved stores yield unknown. Other absent combinations
also yield unknown. No fallback to another tire or device is allowed. Chains and
socks have separate inputs even where an assumed value is lower. The table tests
software behavior and provides no product ordering or device compatibility claim.

The default mode, `evidence_only`, requires a calibrated row. With the bundled
registry it returns unknown everywhere. `synthetic` selects only synthetic rows.
Pass a replacement sequence of Parameter records to change the assumptions.
Keys are tire type, condition, material, device and direction. Optional temperature
(°C) and speed (m/s) ranges are inclusive. Missing required coordinates and
out-of-domain values yield unknown. Overlapping eligible rows are rejected.
A calibrated row needs a traceable reference, source and notes describing the
product, protocol, peak definition, surface preparation and conditions. The caller
must vet those claims. Runtime validation checks field consistency, not authenticity.
Manufacturer, model and certification metadata have no numerical effect.

## Surface interface and uncertainty

Use `simulate_friction` for historical queries. It reconstructs Phase 5B up to
the UTC analysis cutoff. `friction_profile` accepts only synchronized snapshots
already reconstructed as of that time. Timestamp equality cannot establish when
a caller obtained a snapshot. Supply a state at every material or maintenance
boundary and optionally at finer subdivisions. Missing sections stay unknown.
The Phase 5B classifier supplies condition and simultaneous flags. Raw depths,
liquid fraction and temperature remain in profile exports. Missing plowing history
is flagged separately from missing physical observations.

Only the all-season tire without a device on icy asphalt uses a temperature curve. Linear
interpolation of synthetic factors at (−20 °C, 0.90), (−5 °C, 1.00) and (0 °C, 0.75)
scales each central value and both bounds. Outside this range results are unknown.
Other rows are constant scenarios with no speed dependence or implied physical
validity range. Store amounts control classification. Varying depth within a class
has no further numerical effect. Under snow or ice, material-specific rows are
separate hypotheses without a persistent exposed-material multiplier.

Slush uses a direct scenario row when supported. For other mixed stores, synthetic
mode considers alternative dominant contacts from each detected component.
If all component rows exist, return the smallest lower and largest upper bound
without a central estimate. Otherwise the direction is unknown. These are scenario
limits only. Water mass fractions do not determine contact area.

One shared random percentile per trial drives all related bands passed to
`sample_bands`. Uniform draws use lower + percentile × width. The optional triangular
inverse CDF uses the central estimate as its mode. The shared draw assumes perfect
rank dependence for that scenario group. Missing centers stay missing. H uses
10,000 uniform draws, seed 42, bounds 0.20 and 0.40, center 0.30.

## Spatial calculations

The analytical force helper computes μ times normal force in newtons. Experiment A
uses independent scalar inputs. Experiment E assigns the same mathematical input
to both longitudinal directions and leaves lateral unknown. F assigns the same
input to all directions to isolate location. These fixtures bypass tire lookup.

Split at the union of grade, curvature, friction and segment boundaries. For
known interval lengths w and values x, the mean is Σ(wx)/Σw and the population
variance is Σ[w(x−mean)²]/Σw. The weighted percentile is the first sorted value
whose cumulative length reaches the requested fraction of known length.
Coverage divides known by total qualifying length. Unknown distance is always
reported. Conditional extrema with no known support are missing. Width statistics
use known bounds, even for envelopes without centers. Full-route lower and upper
means require complete bound coverage.

Uphill and downhill use signed grade beyond ±1e−9 percentage points. A curve uses
absolute curvature above 1e−12 per meter. Default steep and sharp thresholds are
8% and 50 m radius. Stops use half-open intervals, final endpoint included, and
the next 10 m of grade clipped at route end. Generic stop minima and uncertainty
widths refer to traction. Braking and lateral widths have explicit names.
The demo uses 73 m segments to test partial intersections. The API defaults to 50 m.

## Phase 7A.1 dominant contact experiments

The default `mixed_surface_policy="strict"` preserves Phase 6A. In
`model.estimate_friction`, a mixed state uses the envelope across all supported
stores. A missing directional record prevents an envelope in that direction.
In either case the center is absent. `uncertainty.sample_bands` skips absent
centers, so `risk.monte_carlo._tire_draws` propagates missing friction through
the constraints. Phase 6C excludes incomplete trials from the primary denominator.
A completely empty denominator leaves the route frequency undefined.

For synthetic calls to `simulate` or `historical_targets`, two opt-in policies
use [mixed_surface.py](../src/slopeaware/friction/mixed_surface.py). Both expand
classified mixed and slush sections. Strict retains the direct slush record.
Unknown states and single contacts retain their prior treatment. Evidence-only
calls reject both alternatives. For a custom friction registry, supply the same
registry to profile construction and simulation or use historical_targets.

- `scenario_bounds` takes the smallest lower and largest upper bound by direction
  when all candidates support it. Use `envelope(candidates(section, speed_mps))`
  to inspect a section. A bound never supplies a central estimate.
- `synthetic_mixture` selects one contact per section per trial. Active stores
  follow the existing classification threshold, in the fixed order ice, fresh
  snow, packed snow, liquid water (wet). Exact directional lookups retain the
  same tire, material, device, speed and surface temperature. The continuous
  state still drives snow resistance and clearance. No compartment is removed.

The equal setting scores every contact one. Ice-dominant scores ice four and
others one. Snow-dominant scores each active snow compartment four and others
one. Custom scores require a positive finite entry for each active condition.
For example use `weighting="custom", weights={"ice": 4, "fresh_snow": 1}` for a
two-store experiment. Normalize across all active contacts before sampling.
Missing rows retain their mass and their missing coefficients. The scores are
research assumptions. Water equivalents supply neither area weights nor empirical
probabilities. No coefficient averaging or new calibrated coefficients are used.

One uniform rank from NumPy default_rng([simulation_seed, 701]) per trial selects
the contact by cumulative weight. All sections share that rank. Matching lists
therefore select the same contact across section and elevation boundaries.
Different lists share an ordering assumption, which can overstate spatial dependence.
The selected contact supplies all three directions. A separate shared Phase 6A
percentile varies the bands when tire uncertainty is enabled. Other uncertainty
groups use the selected central values. The contact draw still occurs whenever
the mixture is explicitly selected. Independent interval controls are incompatible
with mixed contact draws. Existing joint vehicle and resistance draws are unchanged.

The analytical controls use 10,000 draws with contact seed 2027 and degenerate
bands at 0.10 and 0.30. The mean and population SD tolerances are 0.005 and
the probability tolerance is 0.025. At demand 0.15 the low contact exceeds
capacity, while substituting the equal-weight mean loses all such exceedances.
The matched sensitivity experiment compares only boundary cases with ice and fresh
snow present. Its changes in conditional means show sensitivity to assumptions.
They cannot validate any of the weighting choices.
