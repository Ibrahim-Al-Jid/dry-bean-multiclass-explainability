"""Loading and splitting the UCI Dry Bean data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "dry_bean.csv.gz"
TARGET = "Class"


def load(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Exact duplicate rows would otherwise land on both sides of a split."""
    out = df.drop_duplicates().reset_index(drop=True)
    return out, len(df) - len(out)


def xy(df: pd.DataFrame):
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET])
    X = df.drop(columns=[TARGET])
    return X, y, le


def split(X: pd.DataFrame, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
