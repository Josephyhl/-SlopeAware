# Pilot dataset schema

The dataset directory is `data/datasets/pilot_v1/`. CSVs use a unique scenario_id as
the join key. All planned rows remain in the main tables. Empty numeric cells mean
missing, undefined or inapplicable according to the corresponding diagnostic.
The labels measure synthetic Monte Carlo constraint frequencies. No field establishes
a real-world accident or road accessibility probability.

| File | Contents |
| --- | --- |
| manifest.json, config.json | Dataset identity, parameters, fingerprints, versions, Git state, execution and performance |
| scenario_manifest.csv | Parent, geometry, road, weather, maintenance, vehicle, seeds, analysis time and scenario choices fixed before labeling |
| splits.csv | One immutable split for each scenario inherited from its parent road |
| feature_schema.json | Closed feature dictionary with name, type, unit, group, definition, availability, role and missing policy |
| features.csv | Join key plus prediction-time inputs only |
| targets.csv | Join key and 15 continuous responses |
| diagnostics.csv | Counts, coverage, identification bounds, statistical precision, critical intervals and computational diagnostics |
| metadata.csv | Plan, content fingerprints, observed maintenance action times and flags, privileged presets, support reasons and label quality |
| failed_scenarios.csv | Error messages indexed by failed scenario IDs |
| checkpoints/progress.json, batches/ | Completed, pending and failed IDs, timestamps and recoverable summary payloads |
| quality_report.json | Missingness, redundancy, eligibility by stratum, split checks and target distributions |
| worker_benchmarks.csv | Optional worker comparison with elapsed time, throughput, speedup and per-process peak memory |
| numerical_summary.csv, group_coverage.csv | Numeric descriptive statistics and observed cell fraction by feature group |
| feature_correlations.csv, feature_rank_correlations.csv | Pairwise Pearson and Spearman matrices using observed pairs |
| training_correlations.csv | Pearson and rank correlations with the primary response on eligible training rows only |

## Feature contract

Use `slopeaware.dataset.features.model_inputs` on features.csv. It removes the join
key and rejects any unexpected, missing or duplicate column. The versioned
[feature dictionary](../src/slopeaware/dataset/schema.py) extends the existing
[role registry](feature_roles.md). The model matrix must never be built by dropping
a few known targets from a joined table. Seeds, design and generator labels, road and
storm identities, sample counts, simulation parameters, quality flags, physical
diagnostics and outcomes remain outside it.

The schema has 88 inputs, including five categorical fields. Terrain, geometry and
interaction features use the existing 8% steep threshold, 50 m sharp radius and 10 m
forward stop window. A straight road has no finite minimum radius. Store an empty
radius and is_straight = 1. Public and private section measures are weighted by
horizontal length. Condition flags can overlap. Estimated surface fields describe
pre-simulation snapshots reconstructed from known input histories before random draws.
Missing state estimates remain missing and have explicit unknown length coverage.
A missing plow age and an observed absence of plowing are different states.

Reported mass and clearance are reserved inputs for independently available measurements.
This pilot has no such reports. Their columns remain empty. The preset values used by
the vehicle model are recorded only in metadata. No imputation, scaling, encoding,
feature removal or training is performed.

## Labels and precision

The primary response is route_exceedance_rate. The five physical rates are
traction_exceedance_rate, hill_start_exceedance_rate, braking_exceedance_rate,
cornering_exceedance_rate and combined_exceedance_rate. The route event is their
logical union within a draw. The additional rates are clearance_exposure_rate and
no_finite_stop_rate. Clearance stays outside the physical union.

For each rate, diagnostics preserve total, applicable, evaluable, exceeded, unknown
and inapplicable counts. Let A denote applicable trials, K complete trials, X hits
among complete trials, and C all confirmed hits including incomplete trials.
The rate is X/K, coverage K/A, and bounds [C/A, (X + A − K)/A]. Denominators of
zero give missing values. The Phase 6C primary bounds also appear as lower_bound and
upper_bound. Standard errors and Wilson 95% limits quantify Monte Carlo sampling
variation. Identification bounds describe missing information. Neither captures
structural model uncertainty. See [accessibility_targets.md](accessibility_targets.md).

The seven remaining responses are expected_min_traction_margin, p05_min_traction_margin,
expected_max_combined_utilization, p95_max_combined_utilization, expected_exceeded_distance_m,
expected_exceeded_distance_ratio and expected_max_continuous_exceeded_distance_m.
The first two pairs summarize finite extrema. Distance responses use trials with
complete spatial evaluation. Diagnostics preserve finite counts, infinite fractions
for extrema, spatial coverage and sample standard errors of means. Binomial hits,
Wilson intervals and missing-event bounds are undefined for continuous means and
quantiles. No binomial interval is assigned to these statistics. The pipeline does
not estimate separate quantile standard errors.

## Quality and analysis

Eligible means the primary target is finite with at least 1,800 evaluable trials and
at least 90% coverage. Partial means finite with insufficient support. Unresolved
means the target is undefined. Failed indicates a processing error. An eligible
primary target does not guarantee an applicable hill-start or braking label.
Eligibility is a diagnostic and never an input.

The report separates exactly zero, exactly one, missing, and interior intervals with
cut points 0.10, 0.25, 0.50, 0.75 and 0.90. Interior boundaries enter the higher bin.
Statistics omit missing labels and use sample standard deviations. All-missing
columns and columns with one observed value are flagged as constant. Near-constant
means a nonconstant column has a single value, including missingness, on at least
99% of rows. High correlation means absolute Pearson r at least 0.95. Correlations
are descriptive and may reflect design or selection effects. No test labels are
used for feature relationships or changes to sampling.

The initial run produced 626 eligible labels, including 447 training rows. Of the
374 unresolved cases, 294 had mixed surface conditions with no central friction
estimate. Among the eligible training rows, 285 labels equal zero and 35 equal one.
Only 127 lie strictly between the endpoints. Saturation and selective missingness
limit the information available for learning intermediate responses. Keep these
limitations visible when interpreting later surrogate evaluations.

## Phase 7A.1 outputs

For pilot_v2 use `slopeaware.dataset.features.pilot_inputs` on features.csv.
The underlying model_inputs validator retains the original closed raw schema.
The proposed matrix excludes both optional measurements and replaces is_straight
with its complement has_curve. It adds has_stop, plowing_unknown and
plow_age_available, yielding 89 inputs across the original seven groups.
The indicators are derived only from observable columns. A known absence of
recent plowing differs from unknown plowing history. A straight road has no
radius and an absent stop inventory differs from zero observed stops.
Missing surface estimates remain missing. No statistical imputation is applied.

- feature_eligibility.json records the proposed column order, missingness types,
  exclusions, algebraic dependencies and training-only redundancy checks.
- sampling_report.json includes the read-only pilot_v1 audit, per-design training
  statistics, reference fingerprint intersections and split counts.
- mixed_surface_report.json summarizes training support. The diagnostics CSV
  stores mixed_surface_detected, mixed_surface_policy, mixture_assumption_source
  and candidate, supported and unsupported counts summed across sections.
  contact_scenarios lists weights, parameter provenance and bands in section
  order. The simulation seed and contact stream reproduce individual choices.
  mixed_surface_coverage_ratio is the length-weighted supported candidate mass
  over multi-store sections, missing when none exist. This is separate from
  the observed fraction of jointly evaluable route trials. Direct slush can
  therefore count toward mixed detection even in a strict comparison.
- Target histograms report all training rows separately from eligible training
  rows. Unknown counts exclude finite partial targets. All descriptive target
  moments, entropy and endpoint shares condition on eligibility. Entropy is
  minus the sum of p log2(p) across the eight nonmissing bins, skipping empty
  bins. The inclusive central band uses the original rates from 0.10 through
  0.90. Validation checks labels for integrity in every split. Exploratory plots
  and correlations exclude held-out rows.
