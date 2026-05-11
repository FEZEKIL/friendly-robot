"""Visualization utilities for model outputs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs") / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_actual_vs_predicted(df: pd.DataFrame, output_path: Path) -> Path:
    """Create a scatter plot comparing true CTR values to model predictions."""
    if "predicted_ctr" not in df.columns:
        raise ValueError("No predictions found. Train the model before plotting.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    min_ctr = min(df["ctr"].min(), df["predicted_ctr"].min())
    max_ctr = max(df["ctr"].max(), df["predicted_ctr"].max())

    plt.figure(figsize=(8, 6))
    plt.scatter(df["ctr"], df["predicted_ctr"], alpha=0.65, color="#2563eb")
    plt.plot([min_ctr, max_ctr], [min_ctr, max_ctr], color="#dc2626", linestyle="--")
    plt.title("Actual vs Predicted CTR")
    plt.xlabel("Actual CTR")
    plt.ylabel("Predicted CTR")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    return output_path
