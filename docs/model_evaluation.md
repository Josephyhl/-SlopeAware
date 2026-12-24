# Phase 7B evaluation protocol

The comparison uses one common eligible training set and a separate eligible
validation set with the reference design. All scores refer to synthetic
simulation targets. The final test labels are reserved. Outputs live under
data/experiments/ml_baseline_v1 and figures under outputs/ml_*.png.

## Scores and selection

The operational prediction is the raw regressor response clipped to [0, 1].
Rank models by validation mean absolute error (MAE) on that bounded scale.
Road-macro and intermediate MAE, high-target underestimation, generalization
gap, latency and serialized size provide secondary comparisons. No subsequent
refitting uses the validation observations.

Both prediction forms and their metrics are retained. MAE multiplied by 100
is an error in percentage points. MSE is the mean squared residual, RMSE its
square root and R² uses the split mean as its reference. Signed residuals are
prediction minus target. Reports include median, maximum, 90th and 95th
percentile absolute errors. Raw excursions are fractions in percent and maximum
distances below zero or above one. The MAE gap is validation minus training.
It combines possible overfitting and changes in scenario distribution.

Target slices separate zero and one and use interior edges 0.10, 0.25, 0.50,
0.75 and 0.90. An internal edge goes into the higher bin. Additional slices
include strictly intermediate targets, the closed central interval [0.10, 0.90],
low values below 0.25, moderate values from 0.25 up to 0.75, high values at
least 0.75, and near-boundary interior observations outside the central interval.
High-target underestimation averages max(actual − prediction, 0) over all high
cases, including zero contributions from overpredictions.

Scenario tables use validation metadata or observed input aggregates solely for
grouping. Grade is maximum absolute grade in percent with breaks at 5, 10 and
15. Estimated snow depth in cm has breaks at 1, 5, 10 and 20. These bins are
left closed. Counts below 30 are flagged as weak. Groups below five retain
their counts with blank performance estimates. These are reporting conventions,
not significance tests.

## Road-level uncertainty

Road-macro MAE and RMSE average the corresponding within-parent metrics with
equal weight per represented road. Configuration-weighted metrics give every
eligible scenario equal weight. Road-level results are sorted by decreasing
MAE within model. Unrepresented roads do not contribute to the bootstrap.

For each of 2,000 replicates with seed 42, sample the represented validation
parents with replacement, drawing the same number as observed. Sum each
selected road's absolute errors and divide by the sum of its eligible counts.
Repeated roads contribute repeatedly. Use identical draws for every model.
The 2.5th and 97.5th percentiles give a conditional interval for configuration
MAE or paired MAE differences. A comparison row subtracts the column named
minus from the first model. This procedure conditions on the trained pipelines
and the generated labels. It omits refit variability and uncertainty about the
physical assumptions.

## Permutation analysis

Use the bounded validation MAE increase across five row permutations with
seed 42. Repeat for the selected model and both tree models, counting any
overlap once. Each original categorical column moves as a unit before encoding.
Group permutations move all selected columns in a group by the same permutation.
The seven groups follow the raw feature dictionary. The reported standard
deviation measures variation across permutations. Redundant predictors can
substitute for one another and permutations can break physical relationships.
Importance describes model reliance and has no causal interpretation.

## Latency

Benchmark serialized models sequentially on CPU with perf_counter. Record one
load per model after checksum verification, then warm each batch size twice.
For each of 30 timed batches at sizes 1, 10, 100 and 1,000, begin with a prepared
feature table and include fitted preprocessing, prediction and clipping. Batch
assembly, artifact loading and file access are excluded. Throughput is batch
size divided by mean seconds. The batch timings include the forest's own
parallel execution. The 30 paired single-route observations share a shuffled
validation order and exclude one additional warm-up route.

The prepared simulator time uses the Phase 6C internal timer with synchronized
physical inputs. It includes dynamics, 2,000 trials and target aggregation.
Full physical time covers run_one, including history generation, reconstruction,
feature extraction, friction lookup, simulation and row diagnostics. Full
surrogate time starts at the same planned scenario and base road, runs the
shared reconstruction and feature extraction, projects and validates inputs
and returns bounded inference with missingness diagnostics. Both omit road
planning, disk export and process startup. Physical replay must recover the
saved response. Speedup is the ratio of mean simulator to mean surrogate
latency for each matching workload. It is hardware and workload dependent.

The first model load in a process can include lazy imports. The model size
table records that first call per model and the median of five additional
deserializations after a warm-up, excluding checksum verification.

## Initial medium_v2 results

The run produced 5,977 eligible training configurations on 1,340 roads and
1,244 validation configurations on 276 roads. The model projection supplied
89 inputs. Twelve constant training columns were dropped, including the
unknown-plowing indicator. It remains in the input contract. Four numeric
missing indicators and the category expansion yielded 96 transformed columns.
Paved and asphalt ratios were identical on the eligible training sample.
Both remain in the baseline. The archived feature schema contains the exact
column lists.

| Regressor | Training MAE | Validation MAE | Validation RMSE | Validation R² | Road-macro MAE |
|---|---:|---:|---:|---:|---:|
| Mean | 0.3202 | 0.3389 | 0.3776 | −0.0075 | 0.3371 |
| OLS | 0.1480 | 0.1535 | 0.2176 | 0.6655 | 0.1523 |
| Ridge | 0.1480 | 0.1535 | 0.2176 | 0.6654 | 0.1523 |
| Random forest | 0.0330 | 0.0792 | 0.1383 | 0.8650 | 0.0789 |
| XGBoost | 0.0184 | 0.0636 | 0.1080 | 0.9177 | 0.0629 |
| MLP | 0.0187 | 0.0880 | 0.1521 | 0.8365 | 0.0890 |

XGBoost ranked first under the predefined criterion. Its grouped 95% interval
was 0.0588–0.0689. The paired forest-minus-XGBoost MAE interval was 0.0115–0.0201.
The same validation rows informed selection and these comparisons. The final
evaluation remains reserved. The MLP stopped after 47 iterations with no
convergence warning. Its MAE gap of 0.0692 was the largest observed.

XGBoost returned raw values below zero for 24.44% of validation cases and above
one for 4.18%. Clipping lowered its MAE from 0.0726 to 0.0636. For 231 targets
at or above 0.75 its mean positive shortfall was 0.1172. Rain followed by
freezing had MAE 0.2131 on 41 examples. Only ten of 150 validation stress
cases qualified. Several materials had no eligible validation examples.
Consequently the aggregate error cannot be extended to unsupported situations.

Mean latency for the selected model was 2.09 ms with prepared inputs and
36.04 ms with feature generation. The corresponding simulator means were
147.87 and 165.00 ms. The resulting 70.8× and 4.58× speedups illustrate the
cost of reconstructing weather and surface inputs even when regression is fast.
