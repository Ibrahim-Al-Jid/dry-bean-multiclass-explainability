import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from bean_explain import data as D
from bean_explain import explain as E


@pytest.fixture(scope="module")
def frame():
    df, n = D.drop_duplicates(D.load())
    return df, n


def test_raw_shape_and_duplicates(frame):
    raw = D.load()
    df, n = frame
    assert raw.shape == (13611, 17)
    assert n == 68 and len(df) == 13543
    assert df.isna().sum().sum() == 0
    assert df[D.TARGET].nunique() == 7


def test_split_stratified_and_disjoint(frame):
    df, _ = frame
    X, y, le = D.xy(df)
    Xtr, Xte, ytr, yte = D.split(X, y, 0.2, 7)
    assert len(Xtr) + len(Xte) == len(X)
    assert not set(Xtr.index) & set(Xte.index)
    for c in range(7):
        assert abs((ytr == c).mean() - (yte == c).mean()) < 0.01
    assert D.TARGET not in X.columns
    assert list(le.classes_) == sorted(le.classes_)


def test_no_duplicate_rows_cross_split(frame):
    df, _ = frame
    X, y, _ = D.xy(df)
    Xtr, Xte, _, _ = D.split(X, y, 0.2, 42)
    assert len(pd.merge(Xtr, Xte, how="inner")) == 0


def test_correlation_groups_finds_copies():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = pd.DataFrame({"a": a, "a2": a * 3 + 0.001 * rng.normal(size=500),
                      "b": rng.normal(size=500), "c": rng.normal(size=500)})
    groups = E.correlation_groups(X, 0.95)
    assert ["a", "a2"] in [sorted(g) for g in groups]
    assert sum(len(g) for g in groups) == 4


def test_grouped_permutation_ranks_signal_over_noise():
    rng = np.random.default_rng(1)
    n = 1500
    s1 = rng.normal(size=n)
    X = pd.DataFrame({"s": s1, "s_copy": s1 + 0.01 * rng.normal(size=n),
                      "noise": rng.normal(size=n)})
    y = (s1 > 0).astype(int)
    m = RandomForestClassifier(100, random_state=0).fit(X, y)
    gp = E.grouped_permutation_importance(m, X, y, [["s", "s_copy"], ["noise"]], n_repeats=5, seed=0)
    top = gp.iloc[0]
    assert top["group"] == "s + s_copy" and top["macro_f1_drop_mean"] > 0.3
    assert gp[gp["group"] == "noise"]["macro_f1_drop_mean"].iloc[0] < 0.05


def test_shap_local_accuracy_and_shapes():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    y = np.digitize(X["a"] + 0.5 * X["b"], [-0.5, 0.5])
    m = XGBClassifier(n_estimators=40, max_depth=3, objective="multi:softprob", random_state=0).fit(X, y)
    ex = shap.TreeExplainer(m)
    sv = E.shap_values_3d(ex, X.iloc[:100])
    assert sv.shape == (100, 4, 3)
    err = E.additivity_error(ex, sv, m.predict(X.iloc[:100], output_margin=True))
    assert err < 1e-3
    table = E.global_shap_table(sv, X.columns, ["l", "m", "h"])
    assert table.shape == (4, 3)
    assert table.mean(axis=1).idxmax() in ("a", "b")
