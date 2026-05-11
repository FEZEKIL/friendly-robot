# CTR Prediction Pipeline with LangGraph Agents

An end-to-end machine learning project that predicts click-through rate (CTR) for online ads using a small multi-agent workflow built with LangGraph.

The pipeline is intentionally simple enough to understand quickly, but structured like a real project: data validation, preprocessing, model training, evaluation, visualization, and reproducible output files are separated into clean modules.

## Why this project matters

CTR prediction is a core machine learning problem in digital advertising. Every ad impression creates a decision point: how likely is this user to click? Better CTR estimates help teams allocate budget, rank ads, and improve campaign performance.

This project demonstrates both the ML workflow and the orchestration pattern behind it. Instead of one long script, three agents coordinate the pipeline:

1. **Preprocessing agent** validates the CSV, encodes `ad_type`, and scales `time_spent`.
2. **Training agent** trains a `RandomForestRegressor`, saves predictions, and reports metrics.
3. **Visualization agent** creates an actual-vs-predicted CTR plot.

## Project structure

```text
.
+-- ctr-pipeline/
|   +-- main.py                  # CLI entrypoint
+-- src/
|   +-- ctr_pipeline/
|       +-- config.py            # Shared settings
|       +-- data.py              # Data loading and preprocessing
|       +-- model.py             # Training and evaluation
|       +-- visualization.py     # Plot generation
|       +-- workflow.py          # LangGraph agent workflow
+-- ctr-prediction-dataset.csv   # Input dataset
+-- requirements.txt
+-- .gitignore
+-- README.md
```

Generated files are written to `outputs/`:

```text
outputs/
+-- processed_ctr_data.csv
+-- ctr_predictions.csv
+-- metrics.json
+-- actual_vs_predicted_ctr.png
```

## Tech stack

- Python
- Pandas
- Scikit-learn
- Matplotlib
- LangGraph

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Optional environment setup:

```powershell
Copy-Item .env.example .env
```

The current pipeline does not require an OpenAI API key because the agents are deterministic LangGraph nodes. `OPENAI_API_KEY` is included for future extensions where agents call an LLM.

## Run the pipeline

From the project root:

```powershell
python .\ctr-pipeline\main.py
```

You can also pass custom paths:

```powershell
python .\ctr-pipeline\main.py --input .\ctr-prediction-dataset.csv --output-dir .\outputs
```

## Run tests

```powershell
python -m unittest discover -s tests
```

## Expected output

The terminal prints an agent log similar to:

```text
Final agent log
------------------------------------------------------------
- Starting CTR prediction multi-agent workflow.
- Preprocessing agent encoded ad_type, scaled time_spent, and saved 1000 rows.
- Training agent fit a Random Forest regressor (MAE=..., R2=...).
- Visualization agent created the actual-vs-predicted CTR plot.
```

The model metrics are saved in `outputs/metrics.json`, and predictions are saved in `outputs/ctr_predictions.csv`.

Because this is a compact learning dataset, the metrics should be read as a pipeline demonstration rather than a production-grade ad ranking benchmark. The value of the project is in the clean, reproducible workflow and agent coordination pattern.

## Dataset

The dataset used in this project contains ad-level features such as:

- `ad_id`
- `user_id`
- `ad_type`
- `time_spent`
- `ctr`

If you need to download it again in PowerShell:

```powershell
Invoke-WebRequest -Uri "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6DBmPiB7A2TTnJCxIizOZg/ctr-prediction-dataset.csv" -OutFile "ctr-prediction-dataset.csv"
```

## What this demonstrates

- Clean Python project structure
- Reusable functions instead of notebook-style code
- Basic automated tests for pipeline components
- LangGraph orchestration with explicit agent responsibilities
- Feature preprocessing for categorical and numerical data
- Supervised regression model training
- Metrics and visualization artifacts for review

## Future improvements

- Add unit tests for preprocessing and training
- Compare multiple models with cross-validation
- Persist the trained model with `joblib`
- Add a small Streamlit dashboard for interactive predictions
