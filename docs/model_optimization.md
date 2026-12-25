# Phase 7B.1 regression experiments

The response is the Phase 6C conditional synthetic route exceedance frequency.
It has no demonstrated calibration to accident outcomes. The experiment keeps
the Phase 7B eligibility rules, split assignments and 89-column deployment
allowlist. To avoid opening a file containing reserved responses, the loader
uses the simulator `actual` column of the split-specific Phase 7B predictions
for XGBoost. It ignores baseline predictions, verifies exact eligible ID order
against medium_v2 metadata, checks coverage and evaluable counts, and checks
split isolation. Only train and validation are accepted.

## Reproduction

Run from the repository root with medium_v2 and trusted local Phase 7B outputs
in place. On the project Mac, LightGBM needs the OpenMP runtime bundled with
the installed scikit-learn wheel. The library path below is local to the shell.

```sh
source .venv/bin/activate
python -m pip install -e '.[dev]'
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=4
export MPLBACKEND=Agg
python scripts/optimize_models.py
python scripts/compare_objectives.py
python scripts/run_ablation.py
python scripts/run_spatial_pairs.py
python scripts/run_learning_curves.py
python scripts/benchmark_optimization.py
python scripts/analyze_optimization.py
python scripts/plot_optimization.py
python -m pytest
ruff check .
ruff format --check .
python -m pip check
git diff --check
```

Run a single study writer. Repeating the commands resumes the SQLite studies,
reuses checksum-verified fitted models and resumes learning curves and spatial
controls. With complete budgets, `optimize_models.py` only exports the stored
studies. For a different experiment, choose fresh versioned directories in
`configs/ml_optimization.json`. Results go to `data/experiments/ml_optimization_v2`,
studies to `data/experiments/optuna_v1`, figures to `outputs/ml_optimization_v2`,
and pipelines, metadata and the environment lock to `artifacts/models/optimized_v2`.
The earlier run, with squared-loss XGBoost as the reference for all downstream
experiments, stays in the matching `v1` directories. Only deserialize trusted
local artifacts.

## Primary model

The primary surrogate is `xgboost_logistic_opt`: XGBoost with the `reg:logistic`
objective and the settings of the logistic study's best trial. It is selected
because it has the lowest mean grouped CV MAE of the four studies, and the
pipeline stops if the configured primary disagrees with that ranking. Validation
results are reported afterwards and play no part in the choice. `logistic_base`
(the same objective with the Phase 7B XGBoost settings, trial 0 of the logistic
study) and squared-loss `xgboost_opt` are kept as references. No experiment
loads the test split.

In grouped CV the logistic study reached 0.0389 MAE against 0.0424 for its
baseline trial and 0.0564–0.0598 for the squared-loss studies. On validation the
primary model has 0.0389 MAE, 0.0866 RMSE and 0.050 high-target shortfall.
`logistic_base` has higher MAE (0.0406) but lower RMSE (0.0799). The tuned model
is closer on exact zeros and ones, while about twenty intermediate or high-target
configurations with much larger errors account for the whole RMSE difference.
The MAE gain over `logistic_base` is not resolved by the road bootstrap
(−0.0017, interval −0.0035 to 0.0002); both are clearly better than `xgboost_opt`.

## Study design

The persistent parent-road key is `parent_id`. Five shuffled GroupKFold
partitions use seed 42 on eligible training rows. Each trial refits feature
selection and preprocessing in each fold. XGBoost and LightGBM reuse the tree
pipeline. CatBoost sees numeric missing values and explicit missing strings
for categorical variables, with native categorical processing. No early stopping
or external validation input enters optimization. Each study minimizes the
unweighted mean of five fold MAEs after clipping predictions to [0, 1].
Fold SD is descriptive. Training oversamples boundary scenarios, so these
estimates and reference validation metrics describe different distributions.

The JSON file specifies search bounds and fixed settings. Each sequential TPE
proposal uses seed 42 plus its trial number and the persisted study history.
A fourth study searches the XGBoost ranges with the `reg:logistic` objective,
so the logistic candidate is chosen by grouped CV rather than on validation.
Each budget includes its original baseline. After three folds a trial can be
pruned if its running MAE exceeds 1.5 times the best completed mean. Pruned
trials are additional to the completed budget. fANOVA importances summarize
variation over the sampled hyperparameters. They do not measure feature value.

## Objectives and evaluation

W0 through W4 use respectively 1, 1+y, 1+2y, 1+4y² and 1+2 I(y≥0.75)
divided by the training mean weight. The validation comparison is unweighted.
Weighting shifts the optimum toward a tilted conditional mean. Asymmetric
squared loss targets an expectile. For residual prediction minus response,
the gradient is 2wr and Hessian 2w with w equal to the specified penalty
below zero and one elsewhere. At zero the implementation takes the right
curvature. The common initial score is the training mean. Doubling the
split penalty, L1, L2 and minimum child Hessian compensates for the factor of
two relative to built-in half-squared loss. Logistic regression trees fit the
continuous fractional targets including endpoints.

The primary metric is bounded MAE. Positive signed error means overprediction.
High shortfall averages the positive part of actual minus bounded prediction
among targets ≥0.75. Low excess averages the reverse positive part below 0.25.
Pareto membership compares MAE and high shortfall, both minimized. The road
bootstrap resamples parent groups with replacement 2,000 times, weighting
configurations by road multiplicity. Intervals are paired percentile estimates
conditional on the fitted models, without multiplicity or selection correction.
Calibration uses ten equal-width prediction bins, left inclusive with 1 in the
last bin. The discrepancy averages absolute bin-mean signed errors weighted
by counts. Sparse bins are descriptive. Freeze transitions span temperatures
below zero and at or above zero during the history.

## Inputs and controls

All ablations, learning curves and permutation importances use the primary
model's objective and settings. Incremental changes
depend on order. Removing one group measures its contribution given remaining
proxies and redundancy. Neither analysis identifies causal effects. D1 assumes
maintenance observations can be supplied externally. D2 includes reconstructed
surface summaries. D3 drops maintenance, dependent snowfall and interaction
fields, and the entire dependent reconstruction because independent estimates
are unavailable. D4 drops the interaction group. D5 retains speed, uphill and
downhill extrema, maximum absolute curvature, six-hour snow, current temperature,
tire, drivetrain and asphalt, dirt and gravel proportions. Repeated feature
sets reuse the same fit. The learning curves use five seeded permutations
of complete training road groups and independent subset preprocessing.
A saturating power law, MAE = floor + gain·r^(−exponent) with r the fraction
of the current training size, is fitted to each ordering to extrapolate beyond
the available data. Six points per ordering constrain the floor weakly, so the
extrapolations indicate direction rather than a forecast.

Independent spatial pairs move the climb (Road D/E), bend, unplowed interval,
icy interval or stop, holding aggregate features constant to numerical precision.
Each factor crosses two tire types with six speeds from 15 to 40 km/h. Both sides
use the same 2,000-trial seed and parameter streams. The icy patch uses a local
freezing-rain reconstruction against a clear background. No patch location
is added to the input schema. Differences are aligned minus separated.
True ties are omitted from ordering accuracy and predicted ties receive no
credit for nonzero differences. The primary model, its interaction-free
ablation and both reference models score the same pairs. These are controlled
probes of representation, not a representative road sample.

The nearest-neighbor diagnostic uses Euclidean distance in the original
training-fitted Ridge transformation, including scaled numeric inputs and
one-hot categories. Compare each validation row to its closest training row.
A 0.20 absolute gap flags a descriptive difference. Near neighbors can differ
in multiple inputs, so these gaps cannot establish an irreducible error floor.
Local placement, hidden vehicle parameters, mixed contact uncertainty and
finite Monte Carlo draws can all contribute. Under independent Bernoulli
trials, the conditional sampling standard error is at most 0.5/√1800 ≈ 0.0118.
Changing the mixture policy could shift responses and was outside this study.

Prepared benchmarks time preprocessing, prediction and clipping against the
Monte Carlo label stage. Full benchmarks replay the same validation scenarios
through feature construction and inference or simulation. Both exclude input
plan creation. Each workload uses 30 warmed measurements. Speedup is a ratio
of mean times. Model load time is separate. No final test performance is inferred.
