# Phase 7B.3 spatial surface features

Phase 7B.2 left one clear blind spot: no model could tell whether an icy patch
sat on a climb or on a flat stretch, because the inputs only summarized how much
of the route was icy. The Phase 5B surface summary already intersected estimated
ice and snow with steep, sharp and stop locations, but the dataset kept only the
length-weighted averages. This phase exposes those intersections and adds the few
that were missing.

## Features

Twenty route features, registered as deployment-derived inputs in
`SPATIAL_SURFACE` (`slopeaware.dataset.schema`):

- steep, steep uphill, steep downhill, sharp and steep-curve distance under ice
  and under snow
- maximum absolute grade and curvature under ice and under snow
- longest continuous icy and snow-covered length
- stops on ice or snow, and the subset with a forward grade of at least 8%

They come from `surface_state_features`, which splits the route at every
geometry vertex, profile vertex and surface-interval boundary, so lengths are
exact intersections rather than resampled approximations. Only the reconstructed
surface state at the prediction cutoff is used; friction coefficients, sampled
contact parameters and simulator outcomes never enter. Steep means an absolute
grade of at least 8% and sharp a radius of at most 50 m, as in Phase 5B.

## Reconstruction

`scripts/reconstruct_surface_features.py` rebuilds every medium_v2 scenario from
`config.json` and the scenario manifest, without running the Monte Carlo stage or
reading targets. It checks the plan hash, manifest and schema first, writes to
`data/datasets/medium_v2_surface_v1`, and compares the 88 original features with
the stored table. All 10,000 scenarios matched exactly (largest difference 0).
The original dataset, splits, labels and earlier artifacts are untouched, and the
loader refuses the new table unless its reconstruction report matched.

## Experiment

`scripts/run_surface_experiment.py` refits the three Phase 7B.2 models with their
existing settings (no new search) on four input sets: A existing features, B plus
spatial surface features, C without the weather group, D spatial features without
the weather group. Training and validation rows are identical across runs, and
configuration A reproduces the Phase 7B.2 validation predictions to 1e-6.
`scripts/plot_surface.py` writes figures to `outputs/ml_surface_v1`; results are in
`data/experiments/ml_surface_v1` and models in `artifacts/models/surface_v1`.

The controlled pairs rerun the five Phase 7B.2 factors as regression checks and
add 120 new pairs: ice on a 10% or 15% climb, the same descending, ice covering an
uphill stop versus a flat stop, ice on a 30 m or 45 m radius bend, and snow on a
steep bend, each against the same patch on flat straight road, with two tires and
six speeds. Every patch is 30 m, so all other inputs match within each pair; the
pipeline asserts this. None of these roads are used for training.

## Results

On validation, adding the spatial features alone (B) leaves MAE of the primary
model unchanged (0.0388 vs 0.0389) but lowers RMSE from 0.0866 to 0.0841. Dropping
weather (C) gives the lowest MAE, 0.0367. D matches C on MAE and RMSE (difference
−0.0004, interval −0.0023 to 0.0015) and has the lowest high-target MAE (0.0501)
and the fewest errors of 0.25 or more (24 vs 32). For squared-loss `xgboost_opt`
the spatial features help clearly (0.0616 to 0.0563 in B).

On the ice pairs every A and C model scores 0% because it predicts identical values
for both sides. With the spatial features all three models order every non-tied
ice pair correctly. The size of the difference is still underestimated: the
primary model predicts about 40–60% of the simulated gap. Training routes are
almost never partly icy (0.1% of training rows), so the models see these features
mostly as on/off copies of steep distance.

Among the 30 largest validation errors of the primary model, D lowers the mean
absolute error from 0.40 to 0.32. Most of these are uniform snow or freezing-rain
routes where the spatial features are zero, so the improvement there comes mainly
from removing weather. The twenty configurations behind the RMSE gap to
`logistic_base` drop from 0.35 to 0.25.

Configuration D is the recommended input set for the next dataset. Those data
should include partial ice and snow cover, otherwise the new features cannot be
learned at their true effect size.
