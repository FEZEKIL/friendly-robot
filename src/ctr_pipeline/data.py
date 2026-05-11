"""Data loading and preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


REQUIRED_COLUMNS = {"ad_id", "user_id", "ad_type", "time_spent", "ctr"}


def load_ctr_data(input_path: Path) -> pd.DataFrame:
    """Load the raw CTR dataset and validate the columns used by the pipeline."""
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    return df


def preprocess_ctr_data(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical fields and scale numeric features for model training."""
    processed = df.copy()

    encoder = LabelEncoder()
    scaler = StandardScaler()

    processed["ad_type_encoded"] = encoder.fit_transform(processed["ad_type"])
    processed["time_spent_scaled"] = scaler.fit_transform(processed[["time_spent"]])

    return processed


def save_dataframe(df: pd.DataFrame, output_path: Path) -> Path:
    """Persist a dataframe as CSV and return the written path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
