"""LangGraph workflow that coordinates the CTR prediction agents."""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Sequence, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from ctr_pipeline.data import load_ctr_data, preprocess_ctr_data, save_dataframe
from ctr_pipeline.model import save_metrics, train_ctr_model
from ctr_pipeline.visualization import plot_actual_vs_predicted


class AgentState(TypedDict, total=False):
    """Shared state passed between LangGraph agents."""

    messages: Annotated[Sequence[str], operator.add]
    input_path: Path
    output_dir: Path
    data: pd.DataFrame
    processed_data_path: Path
    predictions_path: Path
    metrics_path: Path
    plot_path: Path
    metrics: dict[str, float | int]


def preprocessing_agent(state: AgentState) -> AgentState:
    """Load, validate, encode, scale, and save the processed dataset."""
    input_path = Path(state["input_path"])
    output_dir = Path(state["output_dir"])

    raw_data = load_ctr_data(input_path)
    processed_data = preprocess_ctr_data(raw_data)
    processed_data_path = save_dataframe(
        processed_data,
        output_dir / "processed_ctr_data.csv",
    )

    return {
        "data": processed_data,
        "processed_data_path": processed_data_path,
        "messages": [
            (
                "Preprocessing agent encoded ad_type, scaled time_spent, "
                f"and saved {len(processed_data)} rows."
            )
        ],
    }


def training_agent(state: AgentState) -> AgentState:
    """Train the CTR model, score it on a holdout set, and save predictions."""
    output_dir = Path(state["output_dir"])
    result = train_ctr_model(state["data"])

    predictions_path = save_dataframe(
        result.predictions,
        output_dir / "ctr_predictions.csv",
    )
    metrics_path = save_metrics(result.metrics, output_dir / "metrics.json")

    return {
        "data": result.predictions,
        "metrics": result.metrics,
        "predictions_path": predictions_path,
        "metrics_path": metrics_path,
        "messages": [
            (
                "Training agent fit a Random Forest regressor "
                f"(MAE={result.metrics['mae']:.4f}, R2={result.metrics['r2']:.4f})."
            )
        ],
    }


def visualization_agent(state: AgentState) -> AgentState:
    """Generate the final prediction quality chart."""
    output_dir = Path(state["output_dir"])
    plot_path = plot_actual_vs_predicted(
        state["data"],
        output_dir / "actual_vs_predicted_ctr.png",
    )

    return {
        "plot_path": plot_path,
        "messages": ["Visualization agent created the actual-vs-predicted CTR plot."],
    }


def build_workflow():
    """Build and compile the LangGraph multi-agent workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("preprocessing_agent", preprocessing_agent)
    workflow.add_node("training_agent", training_agent)
    workflow.add_node("visualization_agent", visualization_agent)

    workflow.set_entry_point("preprocessing_agent")
    workflow.add_edge("preprocessing_agent", "training_agent")
    workflow.add_edge("training_agent", "visualization_agent")
    workflow.add_edge("visualization_agent", END)

    return workflow.compile()


def run_workflow(input_path: Path, output_dir: Path) -> AgentState:
    """Run the full CTR prediction pipeline."""
    app = build_workflow()
    initial_state: AgentState = {
        "messages": ["Starting CTR prediction multi-agent workflow."],
        "input_path": input_path,
        "output_dir": output_dir,
    }
    return app.invoke(initial_state)
