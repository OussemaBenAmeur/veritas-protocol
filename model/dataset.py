from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


TARGET_CANDIDATES = ("isFraud", "is_fraud", "fraud", "Class", "target", "label")


@dataclass(frozen=True)
class DatasetBundle:
    x_train_normal: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    x_test_normal: np.ndarray
    x_test_fraud: np.ndarray
    scaler: StandardScaler
    feature_names: list[str]


def load_dataset(
    csv_path: str | Path | None = None,
    target_column: str | None = None,
    n_features: int = 20,
    synthetic_samples: int = 10_000,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetBundle:
    """Load fraud data, normalize features, and return normal-only training data."""
    if csv_path:
        x, y, feature_names = _load_csv(Path(csv_path), target_column, n_features)
    else:
        x, y, feature_names = _make_synthetic(synthetic_samples, n_features, random_state)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    x_train_normal_raw = x_train[y_train == 0]
    scaler = StandardScaler()
    scaler.fit(x_train_normal_raw)

    x_train_normal = scaler.transform(x_train_normal_raw).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)
    y_test = y_test.astype(np.int64)

    return DatasetBundle(
        x_train_normal=x_train_normal,
        x_test=x_test_scaled,
        y_test=y_test,
        x_test_normal=x_test_scaled[y_test == 0],
        x_test_fraud=x_test_scaled[y_test == 1],
        scaler=scaler,
        feature_names=feature_names,
    )


def _load_csv(
    csv_path: Path,
    target_column: str | None,
    n_features: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    target = target_column or _infer_target_column(frame.columns)
    if target is None:
        raise ValueError(
            "Could not infer the target column. Pass --target-column or use one of: "
            + ", ".join(TARGET_CANDIDATES)
        )

    y = frame[target].astype(int).to_numpy()
    numeric = frame.drop(columns=[target]).select_dtypes(include=[np.number])
    if numeric.empty:
        raise ValueError("No numeric feature columns found in the dataset CSV.")

    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.fillna(numeric.median(numeric_only=True)).fillna(0)

    variances = numeric.var(axis=0).sort_values(ascending=False)
    selected = list(variances.head(n_features).index)
    features = numeric[selected].to_numpy(dtype=np.float32)

    if features.shape[1] < n_features:
        padding = np.zeros((features.shape[0], n_features - features.shape[1]), dtype=np.float32)
        features = np.concatenate([features, padding], axis=1)
        selected.extend([f"pad_{idx}" for idx in range(n_features - len(selected))])

    return features, y, selected[:n_features]


def _infer_target_column(columns: Iterable[str]) -> str | None:
    column_set = set(columns)
    for candidate in TARGET_CANDIDATES:
        if candidate in column_set:
            return candidate
    return None


def _make_synthetic(
    n_samples: int,
    n_features: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    x, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(4, n_features // 2),
        n_redundant=max(2, n_features // 5),
        n_repeated=0,
        n_classes=2,
        weights=[0.97, 0.03],
        class_sep=2.2,
        flip_y=0.002,
        random_state=random_state,
    )
    feature_names = [f"feature_{idx:02d}" for idx in range(n_features)]
    return x.astype(np.float32), y.astype(np.int64), feature_names
