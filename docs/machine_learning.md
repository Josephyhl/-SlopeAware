# Phase 7B simulator surrogate

The regression target is the Phase 6C route exceedance frequency, conditional on
the simulator and its fully evaluable trials. This experiment cannot establish
accident risk, travel safety or the probability of a road closure. It has no
independent real-world outcomes. See [target definitions](accessibility_targets.md)
and [evaluation](model_evaluation.md).

## Reproduce the experiment

Run from the repository root with Python 3.12. The original pilot directories
are read-only inputs to the overlap and schema audits. Generation without
`--resume` requires a fresh output directory. The commands below can also resume
the saved dataset and recover completed model pipelines.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
export MPLBACKEND=Agg
python scripts/generate_dataset.py --config configs/dataset_medium_v2.json --workers 4 --resume
python scripts/validate_dataset.py --dataset data/datasets/medium_v2
python scripts/prepare_ml_dataset.py
python scripts/train_models.py --resume
python scripts/evaluate_models.py
python scripts/analyze_models.py
python scripts/benchmark_models.py
python scripts/plot_models.py
python scripts/predict_example.py
```

Omit the training resume flag to refit all models. The ML commands default to
[ml_baseline.json](../configs/ml_baseline.json). Use the same configuration for
all stages. On a new machine with the archived run, install the exact packages
from artifacts/models/medium_v2/requirements.lock before installing the editable
project. The adjacent dependency_versions.json records the host and Python version.
Version compatibility matters for joblib. Load only locally generated, trusted
pipelines. The manifest hashes detect accidental changes.

## Sampling and eligibility

[medium_v2](../configs/dataset_medium_v2.json) uses seed 2028, 2,000 synthetic
parent roads with five configurations each and 2,000 Monte Carlo trials per row.
The [pilot v2 design](dataset_generation.md) and [equal contact assumption](friction_model.md)
are unchanged. The size of a checkpoint batch is 50. The train, validation and test
sets contain 1,400, 300 and 300 parent roads. The first uses 45% diverse, 35%
boundary, 15% challenging and 5% stress cases. Each reference split uses 70%
diverse, 20% challenging and 10% stress cases.

Validation checks every generated row for consistency. The modeling loader aligns
unique scenario IDs, verifies split and fingerprint isolation and returns only
training and validation examples. A finite response in [0, 1], at least 1,800
complete trials and at least 90% coverage are required. The stored quality flag
must agree. Unavailable and partial labels remain in the dataset. Analyses describe
performance conditional on support. The stress cases and unsupported materials
can have systematically different eligibility. Prediction completeness alone
cannot establish that a simulated label would be available.

## Features and estimation

The raw CSV retains all Phase 7A.1 fields. The deployment projection follows
[the schema](dataset_schema.md) and the closed [role registry](feature_roles.md).
The ML feature contract is checked against feature_eligibility.json and the first
pilot v2 projection. Simulation metadata is separate. Neither IDs nor the DataFrame
index enter fitting. The four projected indicators preserve curve and stop presence,
unknown plowing and reported plow age. Infinite radius on a straight route becomes
structural missingness. Other infinite inputs are rejected.

Each fitted pipeline selects the same nonconstant, available training columns.
A constant with missing values can still convey information through missingness.
Selection, median imputation, missing indicators, scaling and category vocabularies
use eligible training examples only. The numeric imputer adds indicators for columns
missing during fit. Categorical missing values use an explicit missing token. Unseen
categories encode as an all-zero block. Numerical standardization applies to OLS,
Ridge and the MLP. Trees and the mean baseline receive unscaled numbers.
No target transformations, weights, balancing, feature ranking filters or
hyperparameter searches are used.

Some columns are algebraically related. Signed grade follows from net rise and
distance, steep lengths decompose by direction, surface shares sum to one, and
curve radius is reciprocal to peak curvature. One-hot blocks can also be linearly
dependent with an intercept. Retaining these features can make individual OLS
coefficients unstable. The model feature_schema.json records exact duplicates,
excluded and dropped fields, reasons, group membership and transformed names.

Six pipelines run sequentially. The forest and CPU histogram booster use four
workers each. BLAS is limited to a single thread during fitting. The MLP uses
training loss for its stopping rule, with no internal validation set. Warnings,
iteration count and final loss are recorded in model_manifest.json. The boosting
schedule is fixed. Each pipeline is written atomically and checked against its
own validation predictions after reload.

## Local inference

The interface accepts the complete candidate feature row, before training-only
column removal. Start from independently obtained as-of inputs. A row in the
raw CSV format can be projected with `slopeaware.dataset.features.pilot_inputs`.
Missing measurements stay missing. An omitted column is a schema error.

```python
from slopeaware.ml.artifacts import trusted_path
from slopeaware.ml.inference import load_model

predictor = load_model(trusted_path(config, selected_name))
batch = predictor.predict_batch(candidate_frame)
single = predictor.predict_route(candidate_frame.iloc[0].to_dict())
```

The result includes raw and clipped values, the dataset/model version, the
observed fraction of candidate fields, missing names and a simulation limitation.
Structural absences count as missing for this descriptive fraction. The runnable
example uses the first six distinct eligible validation roads in manifest order.
