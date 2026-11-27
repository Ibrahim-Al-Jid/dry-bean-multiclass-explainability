"""Explainability helpers: permutation importance (single and grouped) and SHAP."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import f1_score


def correlation_groups(X: pd.DataFrame, threshold: float = 0.95) -> list[list[str]]:
    """Group features whose absolute Spearman correlation is above ``threshold``
    (average-linkage clustering on 1 - |rho|). Features inside a group carry
    nearly the same information, so single-feature permutation understates them."""
    rho = X.corr(method="spearman").abs().values
    dist = 1 - rho
    np.fill_diagonal(dist, 0)
    z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(z, t=1 - threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for col, lab in zip(X.columns, labels):
        groups.setdefault(int(lab), []).append(col)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def grouped_permutation_importance(model, X: pd.DataFrame, y, groups: list[list[str]],
                                   n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Drop in macro-F1 when all columns of a group are permuted together (same row shuffle)."""
    rng = np.random.default_rng(seed)
    base = f1_score(y, model.predict(X), average="macro")
    rows = []
    for g in groups:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[g] = X[g].values[perm]
            drops.append(base - f1_score(y, model.predict(Xp), average="macro"))
        rows.append({"group": " + ".join(g), "n_features": len(g),
                     "macro_f1_drop_mean": float(np.mean(drops)), "macro_f1_drop_sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("macro_f1_drop_mean", ascending=False).reset_index(drop=True)


def shap_values_3d(explainer, X: pd.DataFrame) -> np.ndarray:
    """SHAP values as (n_samples, n_features, n_classes) whatever the shap version returns."""
    v = explainer.shap_values(X)
    if isinstance(v, list):
        v = np.stack(v, axis=-1)
    return np.asarray(v)


def global_shap_table(sv: np.ndarray, feature_names, class_names) -> pd.DataFrame:
    """Mean |SHAP| per feature and class."""
    return pd.DataFrame(np.abs(sv).mean(axis=0), index=feature_names, columns=class_names)


def additivity_error(explainer, sv: np.ndarray, proba_margin: np.ndarray) -> float:
    """Max |base + sum(shap) - model margin|: SHAP's local accuracy property."""
    base = np.asarray(explainer.expected_value).reshape(1, -1)
    return float(np.abs(base + sv.sum(axis=1) - proba_margin).max())
