# Customer Spend Intelligence + Agentic Diagnosis System

An end-to-end project for interview conversations with American Express, Goldman Sachs, and similar teams.

This system simulates transaction streams, detects spend anomalies across customer segments, diagnoses the likely root cause with model-backed evidence, and produces a plain-English business narrative through an agent pipeline.

## Why this project works for interviews

It directly matches the kind of problem the Amex professional described:

- monitor spend at scale
- break a movement down by segment
- explain which group moved and why
- convert the analysis into a business story
- gate GenAI behind confidence thresholds

It also fits GS-style internal analytics language:

- low-latency alerting
- explainable models on tabular data
- internal dashboard instead of a consumer product
- reproducible pipeline with MLflow and DuckDB

## System flow

```text
Synthetic transactions / Kafka stream
    ->
DuckDB + feature windows
    ->
PyTorch autoencoder + statistical change scoring
    ->
Anomaly alerts
    ->
Diagnosis engine (KMeans + XGBoost + SHAP)
    ->
Narrative agent
    ->
Human review if confidence is low
```

## What it detects

The project is not limited to a single "Gen Z travel drop" example. The synthetic generator currently injects multiple scenarios:

1. young urban travel pullback
2. premium shopping surge
3. healthcare average-ticket spike
4. tier-3 utilities volume collapse

The detector also classifies several anomaly types:

- `spend_drop`
- `spend_spike`
- `volume_collapse`
- `volume_surge`
- `avg_ticket_drop`
- `avg_ticket_spike`

## Model choices and why

### 1. PyTorch autoencoder for anomaly detection

Why we use it:

- anomaly labels are rare, so unsupervised learning is realistic
- it learns cross-category spend patterns, not just single-column thresholds
- it helps answer "does this whole segment behaviour look unusual?"

What it does:

- builds daily spend vectors for each segment across categories
- learns what normal segment behaviour looks like
- scores recent segment behaviour by reconstruction error

Why it matters:

- a pure threshold can catch a drop
- the autoencoder helps detect unusual overall wallet mix as well

### 2. KMeans for customer segmentation

Why we use it:

- easy to explain in interviews
- fast on tabular customer behaviour data
- good for naming customer profiles in business language

What it does:

- groups customers into five interpretable clusters
- supports phrases like "affluent travel-heavy customers" or "stable family wallet"

### 3. XGBoost + SHAP for diagnosis

Why we use it:

- strong fit for tabular customer data
- better business explainability than a black-box neural net for this stage
- SHAP gives driver-level evidence instead of only a label

What it does:

- learns which customer/category combinations are likely to show severe change
- scores impacted customers for a selected alert
- explains the main drivers behind the movement

### 4. Safe GenAI design

The narrative agent only auto-runs when alert confidence is above the configured threshold.

Below that threshold, the system routes the alert to human review.

This is important interview language:

- GenAI is being used to summarize evidence, not invent evidence
- uncertain cases are escalated instead of fully automated

## Project structure

```text
config/
  settings.py
src/
  agents/
    agent_pipeline.py
  api/
    main.py
  dashboard/
    app.py
  kafka/
    data_simulator.py
  ml/
    anomaly_detector.py
    segmentation_diagnosis.py
  spark/
    database.py
data/
  raw/
  processed/
  models/
setup_and_run.py
README.md
```

## Step-by-step guide

This is the easiest way to explain the project in an interview:

### Step 1. Generate realistic customer and transaction data

Why:

- real card transaction data is private
- synthetic data lets us test controlled anomaly scenarios
- we can create several business situations, not just one example

Command:

```bash
python src/kafka/data_simulator.py
```

### Step 2. Load everything into DuckDB and compute baselines

Why:

- anomaly detection needs a stable baseline
- DuckDB is ideal for local analytical queries and time-based aggregations

Command:

```bash
python src/spark/database.py
```

### Step 3. Train the anomaly detector

Why:

- we want a model that learns normal segment behaviour without labels

Command:

```bash
python src/ml/anomaly_detector.py
```

### Step 4. Train segmentation and diagnosis models

Why:

- segmentation tells us which customer groups exist
- diagnosis tells us which customers are driving a detected move and why

Command:

```bash
python src/ml/segmentation_diagnosis.py
```

### Step 5. Run the full setup in one command

Why:

- this is the fastest path for demos
- it regenerates data, rebuilds the database, trains models, seeds alerts, and runs an agent preview

Command:

```bash
python setup_and_run.py
```

## How to run the interface

After setup, open three terminals from the project root.

### Terminal 1 - FastAPI

```bash
uvicorn src.api.main:app --reload --port 8000
```

### Terminal 2 - Streamlit

```bash
streamlit run src/dashboard/app.py --server.port 8501
```

### Terminal 3 - MLflow

```bash
mlflow ui --port 5000
```

Optional for local LLM narratives:

```bash
ollama serve
ollama pull llama3
```

Open:

- Dashboard: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`
- MLflow: `http://localhost:5000`

## What to show in the dashboard

### Executive Monitor

Show:

- open anomalies
- category trend
- anomaly type mix
- ranked alert feed

Explain:

- this is the monitoring layer
- it answers "what changed and how serious is it?"

### Scenario Explorer

Show:

- supported scenario library
- customer segment map
- spend heatmap by age group and category

Explain:

- the project is broader than one story
- multiple scenarios are covered by the same platform

### Agent Diagnosis

Show:

- structured evidence for one alert
- top impacted segment
- SHAP driver chart
- business narrative

Explain:

- this is where raw data becomes an analyst-grade story

## Strong interview summary

You can say:

> I built a spend intelligence system that monitors transaction behaviour, detects anomalies across customer segments, diagnoses the likely cause using explainable ML, and generates a business narrative through an agent pipeline. I used a PyTorch autoencoder for unsupervised anomaly detection, KMeans for interpretable segmentation, and XGBoost plus SHAP for diagnosis. The system supports multiple anomaly types and only lets the GenAI narrative run automatically when confidence is high; otherwise it escalates to a human reviewer.

## Practical notes

- Kafka is included as an optional stream source, but the local demo works fully without needing a live broker.
- DuckDB is the local analytical store; in production this design maps naturally to Snowflake, BigQuery, or an internal warehouse.
- The current data is synthetic by design, which is the right trade-off for portfolio and placement work.
