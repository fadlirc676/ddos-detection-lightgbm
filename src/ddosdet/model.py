"""Model training and evaluation."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LGBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


def make_model(kind: str = "lightgbm"):
    """Return an unfitted classifier.

    `lightgbm` is the method of the study. `hgb` (scikit-learn's histogram
    gradient boosting) is offered as a baseline and for environments where
    LightGBM cannot be installed (e.g. the CI smoke test).
    """
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**LGBM_PARAMS)
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    raise ValueError(f"unknown model kind: {kind}")


@dataclass
class EvalResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    false_positive_rate: float
    confusion: list[list[int]]
    train_seconds: float
    predict_ms_per_1k: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def evaluate(model, X_train, y_train, X_test, y_test) -> EvalResult:
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    proba = model.predict_proba(X_test)[:, 1]
    pred_ms = (time.perf_counter() - t1) * 1000 / max(len(X_test), 1) * 1000
    pred = (proba >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return EvalResult(
        accuracy=accuracy_score(y_test, pred),
        precision=precision_score(y_test, pred, zero_division=0),
        recall=recall_score(y_test, pred, zero_division=0),
        f1=f1_score(y_test, pred, zero_division=0),
        roc_auc=roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else float("nan"),
        false_positive_rate=fp / (fp + tn) if (fp + tn) else 0.0,
        confusion=[[int(tn), int(fp)], [int(fn), int(tp)]],
        train_seconds=round(train_s, 3),
        predict_ms_per_1k=round(pred_ms, 3),
    )
