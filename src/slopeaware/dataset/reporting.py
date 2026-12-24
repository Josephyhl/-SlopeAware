import pandas as pd

from .schema import CATEGORIES, GROUPS
from .validation import PRIMARY


def statistics(x, y, metadata):
    numeric = x.drop(columns=list(CATEGORIES))
    train = (metadata.split == "train") & (metadata.quality == "eligible")
    selected = numeric.loc[train]
    target = y.loc[train, PRIMARY]
    correlations = []
    for k, series in selected.items():
        pair = pd.concat([series, target], axis=1).dropna()
        valid = len(pair) > 1 and pair.nunique().min() > 1
        correlations.append(
            dict(
                name=k,
                n=len(pair),
                pearson=pair.corr().iloc[0, 1] if valid else None,
                spearman=pair.rank().corr().iloc[0, 1] if valid else None,
            )
        )
    groups = [
        dict(group=k, columns=len(cols), observed_fraction=x[list(cols)].notna().to_numpy().mean())
        for k, cols in GROUPS.items()
    ]
    return dict(
        numerical_summary=numeric.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T,
        feature_correlations=numeric.corr(),
        feature_rank_correlations=numeric.corr(method="spearman"),
        training_correlations=pd.DataFrame(correlations).set_index("name"),
        group_coverage=pd.DataFrame(groups).set_index("group"),
    )
