"""Command line entry point.

Examples
--------
Train on the real dataset (DDoS day of CICIDS2017):

    python -m ddosdet.cli train data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv --k 20

Compare all features vs Information Gain selected features:

    python -m ddosdet.cli compare data/*.csv --k 10 20 30

Smoke test without the dataset:

    python -m ddosdet.cli demo --model hgb
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import clean, load_csvs, to_binary
from .features import InformationGainSelector
from .model import evaluate, make_model


def synthetic(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Small synthetic flow table with the same shape as CICIDS2017 (for demos/tests)."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.45
    df = pd.DataFrame(
        {
            "Flow Duration": np.where(y, rng.exponential(2e4, n), rng.exponential(1e6, n)),
            "Total Fwd Packets": np.where(y, rng.poisson(3, n), rng.poisson(12, n)),
            "Fwd Packet Length Max": np.where(y, rng.normal(20, 5, n), rng.normal(600, 200, n)),
            "Bwd Packet Length Mean": np.where(y, rng.normal(5, 2, n), rng.normal(300, 120, n)),
            "Flow IAT Mean": np.where(y, rng.exponential(1e3, n), rng.exponential(1e5, n)),
            "Init_Win_bytes_forward": np.where(y, 256, rng.integers(1000, 65535, n)),
            "Destination Port": np.where(y, 80, rng.choice([80, 443, 53, 22], n)),
            "Noise A": rng.normal(size=n),
            "Noise B": rng.normal(size=n),
            "Constant": 1,
        }
    )
    df["Flow Bytes/s"] = df["Fwd Packet Length Max"] / (df["Flow Duration"] + 1) * 1e6
    df.loc[rng.choice(n, 10, replace=False), "Flow Bytes/s"] = np.inf
    df["Label"] = np.where(y, "DDoS", "BENIGN")
    return df


def _split(X, y, test_size, seed):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def run(df: pd.DataFrame, k: int | None, model_kind: str, test_size: float, seed: int, out: Path | None):
    X, y = to_binary(clean(df))
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, seed)
    selector = InformationGainSelector(k=k, random_state=seed).fit(X_tr, y_tr)
    model = make_model(model_kind)
    result = evaluate(model, selector.transform(X_tr), y_tr, selector.transform(X_te), y_te)
    summary = {
        "rows": int(len(X)),
        "attack_ratio": round(float(y.mean()), 4),
        "features_total": int(X.shape[1]),
        "features_selected": selector.selected_,
        "model": model_kind,
        **result.as_dict(),
    }
    if out:
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "features": selector.selected_}, out / "model.joblib")
        selector.report().to_csv(out / "information_gain.csv")
        (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(prog="ddosdet")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("csv", nargs="+")
    t.add_argument("--k", type=int, default=20)
    t.add_argument("--model", default="lightgbm", choices=["lightgbm", "hgb", "rf"])
    t.add_argument("--test-size", type=float, default=0.3)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--out", type=Path, default=Path("artifacts"))

    c = sub.add_parser("compare")
    c.add_argument("csv", nargs="+")
    c.add_argument("--k", type=int, nargs="+", default=[10, 20, 30])
    c.add_argument("--model", default="lightgbm", choices=["lightgbm", "hgb", "rf"])

    d = sub.add_parser("demo")
    d.add_argument("--model", default="hgb", choices=["lightgbm", "hgb", "rf"])

    a = p.parse_args(argv)
    if a.cmd == "train":
        s = run(load_csvs(a.csv), a.k, a.model, a.test_size, a.seed, a.out)
        print(json.dumps(s, indent=2))
    elif a.cmd == "compare":
        df = load_csvs(a.csv)
        rows = []
        for k in [None, *a.k]:
            s = run(df, k, a.model, 0.3, 42, None)
            rows.append({"k": k or "all", **{m: s[m] for m in ("accuracy", "precision", "recall", "f1", "false_positive_rate", "train_seconds")}})
        print(pd.DataFrame(rows).to_markdown(index=False) if hasattr(pd.DataFrame, "to_markdown") else pd.DataFrame(rows))
    else:
        s = run(synthetic(), 5, a.model, 0.3, 42, None)
        print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
