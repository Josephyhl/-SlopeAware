from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .dataset import SPATIAL, validate_inputs

LIMIT = (
    "Synthetic conditional simulator frequency only. "
    "Unsupported physical cases can be outside training support."
)


class Predictor:
    def __init__(self, pipeline, version):
        self.pipeline = pipeline
        self.version = version

    def predict_batch(self, features):
        x = validate_inputs(features, SPATIAL if set(SPATIAL) <= set(features) else ())
        raw = self.pipeline.predict(x)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite prediction")
        return pd.DataFrame(
            dict(
                prediction_raw=raw,
                prediction_clipped=np.clip(raw, 0, 1),
                model_version=self.version,
                completeness=x.notna().mean(axis=1),
                missing_inputs=[list(x.columns[row]) for row in x.isna().to_numpy()],
                limitations=LIMIT,
            ),
            index=x.index,
        )

    def predict_route(self, features):
        return self.predict_batch(pd.DataFrame([features])).iloc[0].to_dict()


def load_model(model_path):
    """Load only a trusted, locally produced joblib pipeline."""
    path = Path(model_path)
    return Predictor(joblib.load(path), f"{path.parent.name}/{path.stem}")
