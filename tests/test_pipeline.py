import numpy as np

from ddosdet.cli import run, synthetic
from ddosdet.data import clean, to_binary
from ddosdet.features import InformationGainSelector


def test_clean_removes_inf_and_constant_columns():
    df = clean(synthetic(500))
    assert "Constant" not in df.columns
    assert np.isfinite(df.drop(columns=["Label"]).values).all()


def test_information_gain_ranks_informative_features_first():
    X, y = to_binary(clean(synthetic(2000)))
    sel = InformationGainSelector(k=3).fit(X, y)
    assert "Noise A" not in sel.selected_
    assert "Noise B" not in sel.selected_


def test_pipeline_end_to_end():
    s = run(synthetic(3000), k=5, model_kind="hgb", test_size=0.3, seed=42, out=None)
    assert s["f1"] > 0.95
    assert len(s["features_selected"]) == 5
