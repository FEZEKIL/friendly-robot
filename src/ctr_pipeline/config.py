"""Project configuration values."""

from pathlib import Path


RANDOM_STATE = 42
TEST_SIZE = 0.2
FEATURE_COLUMNS = ["ad_type_encoded", "time_spent_scaled"]
TARGET_COLUMN = "ctr"
DEFAULT_OUTPUT_DIR = Path("outputs")
