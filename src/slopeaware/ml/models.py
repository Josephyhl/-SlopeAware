from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from slopeaware.dataset.schema import CATEGORIES

from .dataset import COLUMNS, SPATIAL

TYPES = dict(
    dummy_regressor=DummyRegressor,
    linear_regression=LinearRegression,
    ridge_regression=Ridge,
    random_forest=RandomForestRegressor,
    xgboost=XGBRegressor,
    mlp=MLPRegressor,
)


def selection(x):
    if list(x) not in (COLUMNS, [*COLUMNS, *SPATIAL]):
        raise ValueError("Unapproved feature matrix")
    dropped = {}
    for k in x:
        if x[k].isna().all():
            dropped[k] = "entirely missing"
        elif x[k].nunique(dropna=False) == 1:
            dropped[k] = "constant"
    return [k for k in x if k not in dropped], dropped


def build(cfg, name, columns):
    if not set(columns) <= {*COLUMNS, *SPATIAL}:
        raise ValueError("Prohibited feature")
    params = cfg["models"][name].copy()
    if name in ("random_forest", "xgboost", "mlp"):
        params["random_state"] = cfg["seed"]
    if name in ("random_forest", "xgboost"):
        params["n_jobs"] = cfg["workers"]
    if name == "mlp":
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    num = [("median", SimpleImputer(strategy="median", add_indicator=True))]
    if name in ("linear_regression", "ridge_regression", "mlp"):
        num.append(("scale", StandardScaler()))
    cat = Pipeline(
        [
            ("missing", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        [
            ("numeric", Pipeline(num), [k for k in columns if k not in CATEGORIES]),
            ("category", cat, [k for k in columns if k in CATEGORIES]),
        ]
    )
    return Pipeline([("preprocess", prep), ("model", TYPES[name](**params))])
