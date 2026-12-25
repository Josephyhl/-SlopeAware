# SlopeAware research model v1.0

**This model approximates a synthetic physical simulator. It has not been
validated against real-world driving outcomes.** Its numbers are only as good as
the simulator's friction, snow, ice and vehicle assumptions, and those were set
from literature ranges, not calibrated against observed crashes, stalls or
road tests.

| | |
|---|---|
| Model | `xgboost_logistic_opt_D`: XGBoost, `reg:logistic` objective, Phase 7B.2 hyperparameters |
| Release | `artifacts/releases/v1.0/` |
| Source artifact | `artifacts/models/large_v1/xgboost_logistic_opt_D.joblib` (sha256 `dfc9db23…36952`) |
| Training data | large_v1 train split: 17,125 eligible configurations from 4,200 parent roads |
| Selected | Phase 7C, from grouped CV and validation results, before the test split was read |
| Test status | large_v1 test split evaluated once in Phase 8A; it must not be reused for model selection |

## Intended use

The model estimates, for one route, vehicle and winter scenario, the fraction of
2,000 Monte Carlo trials in which the simulated vehicle exceeds a traction,
braking, cornering, hill-start or clearance limit (`route_exceedance_rate`). It
returns that estimate in about 2 ms instead of the simulator's 140 ms.

Suitable uses:

- ranking routes or scenarios by simulated difficulty
- research on which road, surface and vehicle factors drive the simulated
  outcome
- screening many scenarios before running the full simulator on the interesting
  ones

It is not for safety-critical decisions, navigation advice to drivers, insurance
or legal judgments, or any use that treats the output as a real-world probability
of losing control.

## Inputs

There are 84 inputs (configuration D):

- **Route geometry and terrain:** grade, curvature, stops, width and length.
- **Surface material and maintenance:** material ratios, plowing, salting and
  sanding.
- **Reconstructed surface state at the prediction time:** snow depth, ice
  thickness, and icy, snow-covered, wet and slush ratios.
- **Twenty spatial intersections of surface state with hazards:** for example,
  steep uphill distance under ice, or icy stops.
- **Vehicle, tire, drivetrain, traction device and speed.**

Raw weather history is deliberately left out. The surface reconstruction already
uses it, and removing it made no measurable difference to accuracy.

The full list, types, units and definitions are in `feature_schema.json`. The
pipeline in `model.joblib` includes its own preprocessing (also saved as
`preprocessing.joblib`). Inputs pass through `validate_inputs`, and missing
optional values are allowed and reported.

Load the release with `slopeaware.ml.final.load_release`. It refuses to load if
any file differs from `checksums.sha256`.

## Target

`route_exceedance_rate` is the share of evaluable Monte Carlo trials with at
least one exceeded constraint anywhere on the route. A configuration is eligible
when at least 1,800 trials are evaluable and the route coverage is complete.
Partial and unresolved configurations, 18% of each split, are excluded from
training and evaluation. The model has never seen them and says nothing about
them. Predictions are clipped to [0, 1].

## Training data

large_v1 has 30,000 synthetic configurations: 6,000 parent roads, 5
configurations each, seed 2029. The roads are split by parent road into 21,000
train, 4,500 validation and 4,500 test configurations. No parent road, geometry,
weather draw or physical scenario is shared between splits; all four overlap
counts were checked and are zero.

A quarter of the training rows come from a spatially heterogeneous design: ice
or snow patches on climbs, curves, descents and stops, produced through
maintenance timing, shade, seepage or shelter. Validation and test keep the
original scenario mix.

Dataset fingerprint: `37aefe77…4ae135`. Plan hash: `29c6de77…5b1137b`. Feature
version 7C. See `docs/large_dataset.md`.

## Independent test results

These are 3,695 eligible test configurations from 827 parent roads, with 95%
intervals from 2,000 road-grouped bootstrap samples. Evaluation coverage is
82.1%, the same as train (81.5%) and validation (82.1%).

| Metric | Test | 95% CI | Validation | Train |
|---|---|---|---|---|
| MAE | 0.0241 | 0.0224–0.0258 | 0.0244 | 0.0101 |
| RMSE | 0.0508 | 0.0473–0.0544 | 0.0514 | 0.0165 |
| R² | 0.981 | 0.978–0.984 | 0.981 | 0.998 |
| Median absolute error | 0.0049 | | 0.0047 | |
| P90 / P95 / P99 absolute error | 0.071 / 0.115 / 0.218 | P95 0.103–0.124 | 0.073 / 0.115 / 0.214 | |
| Maximum absolute error | 0.375 | | 0.418 | |
| Road-macro MAE | 0.0246 | | 0.0249 | |
| Intermediate-target MAE (0 < y < 1, n = 1,524) | 0.0520 | 0.0489–0.0554 | 0.0538 | |
| High-target MAE (y ≥ 0.75, n = 658) | 0.0248 | 0.0218–0.0279 | 0.0278 | |
| High-target underestimation | 0.0167 | | 0.0211 | |
| Low-target overestimation (y < 0.25) | 0.0066 | | 0.0060 | |
| Errors ≥ 0.25 | 24 (0.65%) | | 23 | |

Test results match validation within noise, so the Phase 7C selection was not
overfitted to the validation split. The gap to training error is the expected
in-sample optimism of boosted trees.

Reference models on the same 3,695 rows, with paired road bootstrap differences
from the selected model (negative means the selected model is better):

| Model | Test MAE | Difference [95% CI] |
|---|---|---|
| xgboost_logistic_opt_A | 0.0251 | −0.0010 [−0.0019, −0.0001] |
| xgboost_logistic_opt_C | 0.0247 | −0.0006 [−0.0015, 0.0002] |
| logistic_base_D | 0.0285 | −0.0044 [−0.0053, −0.0036] |
| xgboost_opt_D | 0.0385 | −0.0145 [−0.0160, −0.0129] |

**Calibration.** Across ten equal-width prediction bins, the weighted absolute gap
is 0.010. Between 0.1 and 0.5 the model under-predicts by 2–4 percentage points,
and between 0.5 and 0.9 it over-predicts by the same amount. Predictions are
slightly too spread out in the middle range and well calibrated near 0 and 1.

## Subgroups

The selected model's test MAE by subgroup (full table with counts, road counts
and CIs in `test_subgroups.csv`):

- **Vehicle, drivetrain and speed:** all within 0.018–0.028, with overlapping
  intervals.
- **Tires:** errors are highest for all-season tires (0.031; they have the most
  intermediate targets) and lowest for studded winter tires (0.018).
- **Terrain:** error rises with grade (0.017 on grades under 5%, 0.030 on 15%
  and steeper) and with curve sharpness (0.019 on straight roads, 0.029–0.033
  for minimum radius below 100 m).
- **Snow depth:** error rises with depth, from 0.016 below 1 cm to 0.047 at
  20 cm or more. Routes with 20 cm or more are underestimated on average
  (−0.013).
- **Ice:** fully icy routes have 0.039 against 0.019 for ice-free routes.
- **Weather:** freezing rain is the hardest family (0.056, n = 115), followed by
  prolonged snowfall (0.042). Dry, warm and freeze-thaw-only families are below
  0.01 because their targets are almost all zero.
- **Mixed surfaces:** routes flagged as mixed have 0.036 against 0.020. The
  asphalt–dirt mix is the weakest material (0.034, 81 roads).

Limitations of this breakdown:

- **No partial ice in the test split.** The test split contains no partially
  icy route, because spatial scenarios exist only in training and in the stress
  set. Partial-ice performance comes from the stress set below.
- **Small groups.** Pure dirt (51 rows, 18 roads), gravel (127 rows, 36 roads)
  and radius 50–100 m (103 rows, 22 roads) have wide intervals.
- **Groups overlap.** The subgroups overlap and are not adjusted for multiple
  comparisons, so read them as descriptions, not tests.

## Spatial stress set

The stress set has 1,445 eligible configurations on 373 roads, all spatially
heterogeneous. Its roads, seed and draws are disjoint from large_v1.

| Model | MAE [95% CI] | RMSE | High MAE | Errors ≥ 0.25 |
|---|---|---|---|---|
| **xgboost_logistic_opt_D** | **0.0370 [0.0336, 0.0408]** | 0.0783 | 0.0409 | 33 |
| xgboost_logistic_opt_A | 0.0504 [0.0447, 0.0566] | 0.1147 | 0.0581 | 73 |
| xgboost_logistic_opt_C | 0.0508 [0.0450, 0.0570] | 0.1162 | 0.0582 | 69 |
| logistic_base_D | 0.0416 [0.0382, 0.0452] | 0.0812 | 0.0498 | 38 |

D beats A by 0.0134 (CI 0.0088–0.0187).

By patch type, partially icy routes have MAE 0.055, against 0.083 for
configuration A. Error is highest for patches anchored on descents (0.051) and
stops (0.048), and for seepage patches (0.050).

Controlled pairs move an ice or snow patch onto a hazard or off it, with
everything else fixed:

| Category | Pairs | D ordering | D difference MAE | D magnitude | A / C |
|---|---|---|---|---|---|
| Ice placement | 108 | 100% | 0.131 | 0.86 | all ties |
| Uphill stop | 36 | 100% | 0.081 | 0.88 | all ties |
| Steep curve | 60 | 100% | 0.179 | 0.64 | 63% ordered, 19 ties |
| Snow placement | 36 | 100% | 0.236 | 0.09 | 100% ordered, magnitude ≤ 0.12 |

The model gets the direction of every placement effect right. It recovers most
of the size of ice effects but only a tenth of the size of snow effects.

## Largest errors

The 50 largest test errors (0.20–0.375) are described in `top_errors.csv`,
`failure_modes.csv` and `top_error_profile.csv`.

- **All but one have an intermediate target**, mean 0.50. These are routes where
  the simulator itself is near the edge.
- **Underestimation dominates**: 32 under against 18 over. Underestimated routes
  average 0.50 actual against 0.23 predicted. Overestimated routes average 0.50
  actual against 0.75 predicted.
- **Freezing rain and rain-then-freeze are over-represented** 5.8× and 3.4× (13 of
  50). Prolonged snowfall is over-represented 2.5× (16 of 50).
- **Deep snow (10 cm or more) is over-represented** 2×, and all-season tires
  1.6×.
- **Ice is either absent or total.** 22 of the 50 routes are fully icy, and none
  is partially icy (the test split has none).
- **Freeze transitions are mildly over-represented** (1.6×). These are surface
  temperatures within 1 °C of freezing.
- **Rare combinations are mildly over-represented.** These are vehicle, drivetrain,
  tire and material combinations with fewer than 25 training rows (1.2×, 11 of
  50).
- **Severe errors (≥ 0.25) are rare:** 16 underestimates and 8 overestimates,
  0.65% of the test set.

These findings are descriptive. The model was not changed in response.

## Performance

These figures were measured on an Apple Silicon laptop with 4 threads, using 30
validation scenarios:

| | |
|---|---|
| Single prediction | 1.9 ms median, 2.6 ms P95 |
| Batch of 100 / 1,000 | 2.5 ms / 4.9 ms (about 200,000 configurations/s) |
| Monte Carlo, 2,000 trials | 141 ms prepared, 157 ms end to end |
| Speedup, prepared inputs | 71× |
| Speedup, end to end incl. surface reconstruction | 5.8× |
| Model size | 3.6 MB (preprocessing 12 kB) |
| Warm load | 4.7 ms |

End to end, surface reconstruction takes most of the 27 ms. The model itself is
a small fraction.

## Known limitations

- **Synthetic target.** The model learns a simulator with assumed friction
  coefficients, tire models, snow resistance and vehicle parameters. Errors in
  those assumptions pass straight into the model and do not show in these
  metrics.
- **No real-world validation.** Nothing here has been compared with observed
  driving, crash or stall data.
- **Snow placement.** When snow sits on a curve or a steep section rather than
  elsewhere, the predicted effect is about a tenth of the simulated one.
- **Middle of the range.** The error is concentrated in intermediate targets,
  especially under freezing rain, prolonged snowfall and deep snow.
- **Surface reconstruction is an input.** The model trusts the reconstructed
  surface state. Wrong weather or maintenance inputs give a wrong surface state
  and a confidently wrong prediction.
- **Ineligible configurations.** Partial and unresolved configurations (18%)
  are outside what the model was trained or evaluated on.

## Unsupported scenarios

- Real map data. Map integration does not exist yet.
- Roads, vehicles, tires or speeds outside the generated ranges: speeds above
  40 km/h, trucks, motorcycles, or vehicles towing trailers.
- Surface materials other than asphalt, gravel, dirt and the asphalt–gravel and
  asphalt–dirt mixtures. Concrete, paving stones, compacted, sand and ground
  surfaces do not appear in large_v1.
- Driver behavior, traffic, visibility, and any outcome other than the
  simulator's constraint exceedance.

## Synthetic calibration assumptions

- Friction comes from directional tire–road coefficients sampled within
  literature ranges for each surface state and tire type.
- Snow resistance is depth-dependent.
- Vehicle dynamics are simplified to traction, braking, cornering, hill-start
  and clearance checks.
- Surface state comes from a section-level energy and water balance. Salt does
  not lower the freezing point.
- Monte Carlo uncertainty in the target is about ±0.011 at a rate of 0.5 with
  2,000 trials, so test errors below 0.01 are within simulator noise.

## Reproducibility

The release holds:

- `model.joblib` and `preprocessing.joblib`
- `feature_schema.json` and `model_config.json`
- `dependency_versions.json` and `requirements.lock`
- `dataset_fingerprint.json` and `evaluation_summary.json`
- `manifest.json` (commit, seeds, commands)
- `checksums.sha256`

The `.joblib` files are excluded from Git.

Before reading the test split, `data/experiments/final_evaluation_v1/pre_test_freeze.json`
recorded:

- the checksums of every model, the validation metrics and the split isolation
- the checksums of every dataset table and model file

After the evaluation all of these were rechecked and found unchanged. The test
labels were read once (`test_access.json`). The released model reproduces the
evaluated predictions exactly.

```bash
python scripts/run_final_evaluation.py
python scripts/plot_final.py
```

The release was built from uncommitted working-tree code on top of commit
`e978058`.
