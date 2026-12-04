"""Loading and cleaning CICIDS2017 flow data.

CICIDS2017 is distributed as several daily CSV files produced by CICFlowMeter.
Known quirks handled here:
  * column names have leading/trailing spaces (" Label", " Flow Duration")
  * `Flow Bytes/s` and `Flow Packets/s` contain `Infinity` and NaN
  * a duplicated column (`Fwd Header Length.1`)
  * many exact-duplicate rows
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

LABEL_COL = "Label"
BENIGN = "BENIGN"


def load_csvs(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Read one or more CICIDS2017 CSV files into a single DataFrame."""
    frames = [pd.read_csv(p, low_memory=False, encoding="latin-1") for p in paths]
    if not frames:
        raise ValueError("no CSV files given")
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, drop bad values, duplicates and constant columns."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    if "Fwd Header Length.1" in df.columns:
        df = df.drop(columns=["Fwd Header Length.1"])
    if LABEL_COL not in df.columns:
        raise KeyError(f"expected a '{LABEL_COL}' column")

    features = df.columns.drop(LABEL_COL)
    df[features] = df[features].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.drop_duplicates()

    constant = [c for c in features if df[c].nunique() <= 1]
    df = df.drop(columns=constant)
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    return df.reset_index(drop=True)


def to_binary(df: pd.DataFrame, attack: str = "DDoS") -> tuple[pd.DataFrame, pd.Series]:
    """Return X and y where y = 1 for the chosen attack label and 0 for BENIGN.

    Rows with other attack labels are dropped so the task stays DDoS-vs-benign,
    matching the Friday-WorkingHours-Afternoon-DDos scenario.
    """
    keep = df[LABEL_COL].isin([BENIGN, attack])
    sub = df.loc[keep]
    y = (sub[LABEL_COL] == attack).astype(int)
    X = sub.drop(columns=[LABEL_COL])
    return X, y
