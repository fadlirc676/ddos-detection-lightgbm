"""Information Gain feature selection.

Information Gain IG(Y; X) = H(Y) - H(Y | X) is the mutual information between a
feature and the class. For continuous flow features it is estimated with the
k-nearest-neighbour estimator in scikit-learn (`mutual_info_classif`).
Selection is fitted on the training split only to avoid leakage.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif


@dataclass
class InformationGainSelector:
    k: int | None = 20
    threshold: float | None = None
    random_state: int = 42
    sample_size: int | None = 200_000
    scores_: pd.Series = field(init=False, default=None)
    selected_: list[str] = field(init=False, default_factory=list)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "InformationGainSelector":
        if self.sample_size and len(X) > self.sample_size:
            idx = X.sample(self.sample_size, random_state=self.random_state).index
            Xs, ys = X.loc[idx], y.loc[idx]
        else:
            Xs, ys = X, y
        scores = mutual_info_classif(Xs.values, ys.values, random_state=self.random_state)
        self.scores_ = pd.Series(scores, index=X.columns).sort_values(ascending=False)
        chosen = self.scores_
        if self.threshold is not None:
            chosen = chosen[chosen >= self.threshold]
        if self.k is not None:
            chosen = chosen.head(self.k)
        self.selected_ = list(chosen.index)
        if not self.selected_:
            raise ValueError("no feature passed the selection criteria")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_]

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def report(self) -> pd.DataFrame:
        return self.scores_.rename("information_gain").to_frame().assign(
            selected=lambda d: d.index.isin(self.selected_)
        )
