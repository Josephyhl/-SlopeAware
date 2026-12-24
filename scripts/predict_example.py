from pathlib import Path

import pandas as pd

from slopeaware.dataset.checkpoint import atomic, read
from slopeaware.ml.artifacts import trusted_path
from slopeaware.ml.configuration import options
from slopeaware.ml.dataset import load
from slopeaware.ml.inference import load_model


def example(cfg):
    out = Path(cfg["results"])
    name = read(out / "summary.json")["selected"]
    predictor = load_model(trusted_path(cfg, name))
    sample = load(cfg["dataset"])["validation"]
    ids = sample.meta.drop_duplicates("parent_id").index[:6]
    prediction = predictor.predict_batch(sample.x.loc[ids])
    report = pd.concat([sample.y.loc[ids].rename("simulator"), prediction], axis=1).reset_index()
    print(report.iloc[:, :6].to_string(index=False))
    print(predictor.predict_route(sample.x.loc[ids[0]].to_dict()))
    atomic(out / "example_predictions.csv", report)


if __name__ == "__main__":
    example(options())
