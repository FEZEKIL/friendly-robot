"""Command-line entrypoint for the CTR prediction multi-agent workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ctr_pipeline.workflow import run_workflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the LangGraph multi-agent CTR prediction pipeline."
    )
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "ctr-prediction-dataset.csv"),
        help="Path to the raw CTR CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs"),
        help="Directory where processed data, metrics, and plots will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    final_state = run_workflow(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
    )

    print("\nFinal agent log")
    print("-" * 60)
    for message in final_state["messages"]:
        print(f"- {message}")

    print("\nArtifacts")
    print("-" * 60)
    print(f"Processed data: {final_state['processed_data_path']}")
    print(f"Predictions:    {final_state['predictions_path']}")
    print(f"Metrics:        {final_state['metrics_path']}")
    print(f"Plot:           {final_state['plot_path']}")


if __name__ == "__main__":
    main()
