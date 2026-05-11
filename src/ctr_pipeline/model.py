"""Model training utilities for CTR prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from ctr_pipeline.config import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


@dataclass(frozen=True)
class ModelResult:
    """Trained model outputs and evaluation metrics."""

    predictions: pd.DataFrame
    metrics: dict[str, Union[float, int]]


def train_ctr_model(df: pd.DataFrame) -> ModelResult:
    """Train a Random Forest regressor and append predictions to the dataset."""
    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_features:
        missing = ", ".join(missing_features)
        raise ValueError(f"Data must be preprocessed before training. Missing: {missing}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    test_predictions = model.predict(X_test)
    full_predictions = df.copy()
    full_predictions["predicted_ctr"] = model.predict(X)

    metrics = {
        "mae": mean_absolute_error(y_test, test_predictions),
        "mse": mean_squared_error(y_test, test_predictions),
        "rmse": mean_squared_error(y_test, test_predictions) ** 0.5,
        "r2": r2_score(y_test, test_predictions),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }

    return ModelResult(predictions=full_predictions, metrics=metrics)


def save_metrics(metrics: dict[str, Union[float, int]], output_path: Path) -> Path:
    """Write model metrics as a small JSON file."""
    import json

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return output_path
