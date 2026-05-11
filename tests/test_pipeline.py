"""Focused tests for the CTR pipeline modules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ctr_pipeline.data import preprocess_ctr_data
from ctr_pipeline.model import train_ctr_model


class CTRPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw_data = pd.DataFrame(
            {
                "ad_id": range(1, 11),
                "user_id": range(101, 111),
                "ad_type": [
                    "banner",
                    "popup",
                    "video",
                    "banner",
                    "popup",
                    "video",
                    "banner",
                    "popup",
                    "video",
                    "banner",
                ],
                "time_spent": [12, 45, 31, 28, 52, 17, 40, 23, 37, 49],
                "ctr": [0.10, 0.30, 0.22, 0.18, 0.35, 0.15, 0.27, 0.20, 0.25, 0.33],
            }
        )

    def test_preprocess_adds_model_features(self) -> None:
        processed = preprocess_ctr_data(self.raw_data)

        self.assertIn("ad_type_encoded", processed.columns)
        self.assertIn("time_spent_scaled", processed.columns)
        self.assertEqual(len(processed), len(self.raw_data))

    def test_train_model_returns_predictions_and_metrics(self) -> None:
        processed = preprocess_ctr_data(self.raw_data)
        result = train_ctr_model(processed)

        self.assertIn("predicted_ctr", result.predictions.columns)
        self.assertIn("mae", result.metrics)
        self.assertIn("rmse", result.metrics)
        self.assertEqual(len(result.predictions), len(self.raw_data))


if __name__ == "__main__":
    unittest.main()
