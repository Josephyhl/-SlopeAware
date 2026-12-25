from dataclasses import dataclass

import numpy as np


def weights(y, strategy):
    y = np.asarray(y, float)
    w = {
        "W0": np.ones_like(y),
        "W1": 1 + y,
        "W2": 1 + 2 * y,
        "W3": 1 + 4 * y**2,
        "W4": 1 + 2 * (y >= 0.75),
    }[strategy]
    return w / w.mean()


@dataclass(frozen=True)
class Asymmetric:
    under: float
    over: float = 1.0

    def __post_init__(self):
        if not all(np.isfinite(w) and w > 0 for w in (self.under, self.over)):
            raise ValueError("Invalid loss weights")

    def __call__(self, y, p, sample_weight=None):
        r = p - y
        h = 2 * np.where(r < 0, self.under, self.over)
        if sample_weight is not None:
            h = h * sample_weight
        return h * r, h


def asymmetric_params(params, under, mean):
    # XGBoost's built-in squared error uses half the requested loss.
    scaled = {k: 2 * params[k] for k in ("reg_alpha", "reg_lambda", "min_child_weight", "gamma")}
    return params | scaled | dict(objective=Asymmetric(under), base_score=float(mean))
