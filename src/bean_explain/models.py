"""Candidate models."""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def candidates(seed: int = 42) -> dict:
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=seed)),
        "Random forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "Hist gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=300, max_depth=None, random_state=seed),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
            colsample_bytree=0.8, objective="multi:softprob", eval_metric="mlogloss",
            n_jobs=4, random_state=seed),
    }
