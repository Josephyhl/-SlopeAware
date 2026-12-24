# Feature roles for a future surrogate

The machine-readable registry is [FEATURE_ROLES](../src/slopeaware/risk/diagnostics.py).
Use deployment_features(record) to project an input record through its closed allowlist.
Unknown names are excluded by default. Explicit requests containing an unapproved name
raise ValueError. The registry contains examples of privileged fields and a complete
list of allowed names. New exports are excluded until reviewed.

| Role | Examples | Default eligibility |
| --- | --- | --- |
| deployment | Road distance, elevation, material, speed, stop inventory, observed weather, plowing history, vehicle type, transmission, drivetrain, tires, optional measured mass and clearance | Yes, if available by the prediction cutoff |
| derived | Signed grade, maximum and average grade, curvature, steep curve distance, historical snowfall and as-of snow or ice estimates | Yes, if independently computable before target generation |
| latent | Trial index, random seed, sampled friction, utilization, rolling and snow coefficients, simulation-only depths and forces | No |
| diagnostic | Force margins, utilization, constraints, exposure, trial outcomes, rates, counts, uncertainty intervals, coverage and runtime | No |

The registry filters names. It cannot establish how a value was obtained. Build inputs
from an independent as-of snapshot. Never use a target export as the input table.
For example, the synthetic preset mass in an export and an observed vehicle mass may
have the same field name. Only the latter qualifies as a deployment measurement.
Similarly, estimated_snow_depth_cm must be reconstructed from information available
at the cutoff. Do not rename a sampled state to make it eligible.

Use timezone-aware analysis_time and the historical reconstruction path. A timestamp on
a precomputed snapshot cannot prove that no later observation influenced it. Weather
aggregates must end by that cutoff. Exclude subsequent observations, retrospectively
corrected maintenance reports and future storm totals. Preserve missing measurements.

Keep road, storm, vehicle and scenario identifiers as join or grouping keys. Related
draws and overlapping segments from the same road or storm should stay together in any
future evaluation split. Reserve all counts, diagnostics and targets for label construction
and evaluation. Phase 6C performs no training or feature selection against labels.
