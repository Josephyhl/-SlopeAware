# Phase 7C large dataset and spatial sampling

Phase 7B.3 showed that the spatial surface features let the model order icy
climbs and curves correctly, but at only 40–60% of the simulated magnitude,
because medium_v2 contained almost no partially covered routes (0.1% of training
rows). This phase triples the dataset, adds a spatially heterogeneous training
design, and measures how much each change contributes.

## Datasets

| | large_v1 | spatial_stress_v1 | medium_v2 (kept) |
|---|---|---|---|
| Configurations | 30,000 (6,000 roads × 5) | 2,000 (400 roads × 5) | 10,000 |
| Monte Carlo trials | 2,000 | 2,000 | 2,000 |
| Seed | 2029 | 2030 | 2027 |
| Splits | 21,000 / 4,500 / 4,500 | validation only | 7,000 / 1,500 / 1,500 |
| Raw features | 108 (88 + 20 spatial) | 108 | 88 |

Splits are grouped by parent road, so no geometry or weather draw crosses
splits. The stress set uses a separate seed and road pool, and the loader
rejects any parent road shared with large_v1. Earlier datasets, artifacts and
results are unchanged; medium_v2's plan hash and fingerprint were rechecked.

Feature version `7C` stores the twenty `SPATIAL_SURFACE` columns alongside the
original 88 and writes responses per split (`labels_train.csv`,
`labels_validation.csv`, `labels_test.csv`). The experiment code reads only the
first two. The generator's own validation pass still reads `targets.csv` for
range and consistency checks; nothing in that pass reaches a model.

## Spatial sampling

The `spatial` training design takes 25% of the training rows (5,250). It is not
used in validation or test, which keep the original diverse/challenge/stress
mix. Each spatial row places one to three patches covering 5–95% of the route,
anchored to climbs, descents, curves, stops or anywhere, and gives them one of
four physical causes:

- **maintenance**: the patch is plowed or salted on a different schedule
- **shade**: lower solar absorptivity inside the patch
- **seep**: no drainage, with standing meltwater at the start
- **shelter**: no precipitation reaches the section (bridges, tree cover,
  garages, driveways)

Each mechanism changes only an input to the existing surface model: section
weather, initial state, absorptivity or maintenance timing. The surface state
and the labels then come from the usual simulation, so water mass balance holds.
The tests check this for all four mechanisms. Patch placement, mechanism and
coverage are kept in metadata only and are never model inputs.

Results of the sampling:

- 34.3% of spatial training rows end with partial ice and 19.6% with partial
  snow. Most of this comes from seep and shelter.
- Maintenance alone almost never produces partial cover, because salt does not
  lower the freezing point in this model.
- After overlapping patches merge, a few routes fall below the nominal 5%
  coverage floor; the minimum is about 3.7%.
- Partial icy ratios span 0.05–1.0 with a median of 0.49.
- Validation and test remain at about 0.03% partial ice, matching medium_v2.

## Data quality

| | Eligible | Partial | Unresolved |
|---|---|---|---|
| large_v1 train | 17,125 | 2,091 | 1,784 |
| large_v1 validation | 3,695 | 386 | 419 |
| spatial_stress_v1 | 1,445 | 177 | 378 |

Most unresolved rows come from the stress design (where nearly every trial
fails before the route is covered) and from 19% of spatial rows. Only eligible
rows are used.

Training labels have mean 0.305 and median 0.10. The 0.25–0.75 band holds 5,027
rows (26%).

Generation on 4 workers (Apple Silicon, 16 GB):

| | large_v1 | spatial_stress_v1 |
|---|---|---|
| Wall time | 29.1 min | 2.7 min |
| Throughput | 17.2 configurations/s (34k trials/s) | 12.3/s |
| Peak memory | 1.73 GB parent, 139 MB per worker | 0.21 GB |
| Size on disk | 538 MB (128 MB tables) | 40 MB |

Memory grows with the number of assembled rows, not with trials, so a
100,000-configuration run should peak at about 5–6 GB. At the measured rate
it would take about 1.6 h and roughly 1.8 GB of disk.

## Models

The three Phase 7B.2 models were refit with their stored hyperparameters (no
Optuna) on feature configurations A (77 inputs), C (A without the raw weather
group, 64) and D (C plus the spatial features, 84). Preprocessing is fit on
training rows only.

Validation (large_v1, 3,695 rows, 827 roads):

| Model | Config | MAE [95% CI] | RMSE | R² | Intermediate MAE | High MAE | P99 | Errors ≥ 0.25 |
|---|---|---|---|---|---|---|---|---|
| xgboost_logistic_opt | A | 0.0250 [0.0234, 0.0266] | 0.0520 | 0.980 | 0.0547 | 0.0291 | 0.223 | 25 |
| xgboost_logistic_opt | C | 0.0249 [0.0233, 0.0264] | 0.0527 | 0.980 | 0.0545 | 0.0295 | 0.219 | 23 |
| **xgboost_logistic_opt** | **D** | **0.0244 [0.0229, 0.0260]** | **0.0514** | **0.981** | **0.0538** | **0.0278** | **0.214** | **23** |
| logistic_base | D | 0.0284 [0.0268, 0.0300] | 0.0546 | 0.978 | 0.0572 | 0.0368 | 0.217 | 24 |
| xgboost_opt | D | 0.0392 [0.0371, 0.0414] | 0.0716 | 0.963 | 0.0735 | 0.0645 | 0.263 | 51 |

Spatial stress set (1,445 rows, 373 roads):

| Model | Config | MAE [95% CI] | RMSE | High MAE | High underestimation | P99 | Errors ≥ 0.25 |
|---|---|---|---|---|---|---|---|
| xgboost_logistic_opt | A | 0.0504 [0.0447, 0.0566] | 0.1147 | 0.0581 | 0.0510 | 0.465 | 73 |
| xgboost_logistic_opt | C | 0.0508 [0.0450, 0.0570] | 0.1162 | 0.0582 | 0.0509 | 0.479 | 69 |
| **xgboost_logistic_opt** | **D** | **0.0370 [0.0336, 0.0408]** | **0.0783** | **0.0409** | **0.0306** | **0.368** | **33** |
| logistic_base | D | 0.0416 [0.0382, 0.0452] | 0.0812 | 0.0498 | 0.0423 | 0.362 | 38 |
| xgboost_opt | D | 0.0495 [0.0455, 0.0538] | 0.0939 | 0.0725 | 0.0699 | 0.390 | 61 |

On the reference validation set, D and A are statistically tied (difference
0.0006, CI −0.0002 to 0.0013). On the stress set, D is better by 0.0134 (CI
0.0088–0.0187), halves the errors above 0.25, and reduces high-target
underestimation by 40%. Dropping raw weather (C versus A) changes nothing on
either set. xgboost_logistic_opt beats both references under every
configuration, so it remains the primary model, with D as the feature set.

Validation MAE is not directly comparable with the 0.0371 measured on medium_v2
in Phase 7B.3, because the validation rows differ. The scaling experiment below
gives the like-for-like view.

## Size versus sampling

Training subsets are nested prefixes of shuffled parent roads, in three
orderings. All are scored on the same validation and stress sets with
xgboost_logistic_opt on configuration D. The *enriched* arm samples from all
training roads; the *reference* arm excludes the spatial design. The reference
pool has 13,335 eligible rows, so matched comparisons stop at 13,000. The full
17,125-row fit is a single run.

| Arm | Rows | Validation MAE | Stress MAE | Stress high MAE | Ice magnitude (climb / curve) |
|---|---|---|---|---|---|
| reference | 5,000 | 0.0363 | 0.0605 | 0.0775 | 0.42 (0.51 / 0.24) |
| enriched | 5,000 | 0.0362 | 0.0498 | 0.0573 | 0.67 (0.72 / 0.64) |
| reference | 10,000 | 0.0286 | 0.0549 | 0.0581 | 0.46 (0.56 / 0.35) |
| enriched | 10,000 | 0.0290 | 0.0415 | 0.0480 | 0.72 (0.78 / 0.74) |
| reference | 13,000 | 0.0266 | 0.0537 | 0.0585 | 0.46 (0.56 / 0.33) |
| enriched | 13,000 | 0.0266 | 0.0394 | 0.0433 | 0.79 (0.83 / 0.80) |
| enriched | 15,000 | 0.0256 | 0.0379 | 0.0403 | 0.82 (0.86 / 0.83) |
| enriched | 17,125 | 0.0244 | 0.0370 | 0.0409 | 0.86 (0.89 / 0.89) |

The standard deviation across orderings is at most 0.0013 for every MAE.

The two effects separate cleanly:

- **Size** drives validation error. At matched budgets the enriched and
  reference arms are within 0.0005, so giving a quarter of the budget to spatial
  scenarios costs nothing on the reference distribution. Validation MAE falls as
  roughly n^−0.32, and high-target MAE as n^−0.41.
- **Sampling** drives spatial error. Without spatial rows, stress MAE levels off
  near 0.054, and ice magnitude stays near 0.46 however much data is added. With
  them, 5,000 enriched rows already beat 13,000 reference rows on the stress set.

## Controlled pairs

These are the 180 Phase 7B.3 pairs. The ice patch is aligned with the hazard or
moved off it, and everything else is held fixed. Ordering counts only pairs with
a non-zero simulated difference. Magnitude is the predicted difference divided
by the simulated one.

xgboost_logistic_opt:

| Factor | A / C ordering | D ordering | D difference MAE, 7B.3 → 7C | D magnitude, 7C |
|---|---|---|---|---|
| Ice, original | 0 (all ties) | 1.00 | 0.617 → 0.227 | 0.77 |
| Ice on 10% / 15% climb | 0 (all ties) | 1.00 | 0.398 / 0.303 → 0.108 / 0.127 | 0.91 / 0.87 |
| Ice at uphill stop, 10% / 15% | 0 (all ties) | 1.00 | 0.422 / 0.382 → 0.109 / 0.128 | 0.90 / 0.87 |
| Ice on 30 m / 45 m curve | 0 (all ties) | 1.00 | 0.516 / 0.395 → 0.163 / 0.141 | 0.87 / 0.93 |
| Ice on 15% descent | 0 (all ties) | 1.00 | 0.285 → 0.152 | 0.54 |
| Snow on 30 / 45 m curve | 1.00 | 1.00 | 0.229 / 0.300 → 0.221 / 0.287 | 0.08 / 0.09 |
| Unplowed | 1.00 | 1.00 | 0.209 → 0.199 | 0.10 |

Without spatial inputs, ice placement is invisible to every model. With them,
xgboost_logistic_opt now reproduces 87–93% of the simulated effect on climbs,
stops and curves, and the pair difference error fell by two thirds compared
with Phase 7B.3. Descents improved less
(0.54).

Snow placement is still under-predicted by an order of magnitude. Every model
orders it correctly but predicts about 0.02 against a simulated 0.24–0.31.
Partial snow appears in only 19.6% of spatial rows, almost all from shelter
patches, so the sampling has not yet reached the snow-on-curve region.

## Latency

Thirty validation scenarios were timed end to end:

- Prediction from prepared inputs takes 1.75 ms, against 144 ms for the
  2,000-trial Monte Carlo, an 82× speedup.
- From raw geometry, including surface reconstruction, the model takes 26 ms
  against 160 ms, a 6.2× speedup.
- Surface reconstruction dominates the 26 ms, so the spatial features add no
  measurable cost.

The D model file is 3.6 MB.

## Recommendation

Expanding to 100,000 configurations is still worthwhile, but as a targeted
expansion, not a scale-up of the same mix:

- The scaling curves are not flat. Extrapolating the enriched arm to about
  57,000 eligible training rows (100k configurations at the current split and
  eligibility) gives validation MAE near 0.017, high MAE near 0.017 and stress
  MAE near 0.027. This is a fit to a fourfold range, so treat it as indicative.
- The cost is modest: about 1.6 h on this machine, 5–6 GB peak memory and
  1.8 GB on disk.
- Size alone will not fix the remaining spatial gap; the reference arm shows
  that. The next dataset should keep the spatial design at about 25% and
  rebalance it toward partial snow on curves and descents, for example by
  raising shelter weight and adding curve and descent anchors for snow
  weather.
- Stress-design rows end unresolved 93% of the time, and spatial rows 19% of
  the time, so they spend simulation time without producing labels. These
  should be filtered at the planning stage, or given a fallback label, before
  100k configurations are spent.

## Running

```bash
python scripts/generate_dataset.py --config configs/dataset_large_v1.json --resume
python scripts/generate_dataset.py --config configs/dataset_spatial_stress_v1.json --resume
python scripts/run_large_experiment.py
python scripts/plot_large.py
```

Results are in `data/experiments/ml_large_v1`, models in
`artifacts/models/large_v1`, and figures in `outputs/ml_large_v1`. Scaling runs
are checkpointed in `scaling_runs.csv`, so an interrupted run resumes where it
stopped.

## Test split status

The large_v1 test split was evaluated once in Phase 8A
(`docs/model_card_v1.md`), and the read is logged in
`data/experiments/final_evaluation_v1/test_access.json`. It is no longer an
untouched hold-out. It must not be used for model selection, tuning or early
stopping. Future model comparisons need a new reserved split or a new dataset.
