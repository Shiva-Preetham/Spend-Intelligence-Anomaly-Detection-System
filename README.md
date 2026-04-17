# Spend Intelligence — Anomaly Detection System
# Customer Spend Intelligence + Agentic Diagnosis System

> Real-time spend anomaly detection with multi-agent AI diagnosis.  
> Built to replicate what Amex, Razorpay, and PhonePe do internally — detecting spend drops, diagnosing root causes, generating business narratives.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![Kafka](https://img.shields.io/badge/Kafka-7.5-red)](https://kafka.apache.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B)](https://streamlit.io)

**Live Demo:** [your-huggingface-space-url]

---

## What This System Does

A credit card company detects that travel spend has dropped 34% in the past 7 days.
This system:

1. **Detects** the anomaly automatically using a PyTorch Autoencoder
2. **Diagnoses** which customer segment caused it using XGBoost + SHAP
3. **Explains** why with a plain-English business narrative written by an LLM agent
4. **Escalates** to human review when confidence is below threshold (safe GenAI)

This is the exact workflow described by an Amex data scientist:
> *"If travel spend goes down → break down by age/income/score → Gen Z spends less → write the story."*

---

## Architecture

```
Kafka Stream → PySpark Features → DuckDB → Anomaly Detector (PyTorch)
                                                     ↓
                                            LangGraph Agents:
                                            Monitor → Diagnosis → Narrative
                                                          ↓
                                                    FastAPI → Streamlit
```

### System Layers

| Layer | Technology | Why This Choice |
|-------|-----------|-----------------|
| Streaming | Apache Kafka | Industry standard for financial event streams. Used by Razorpay, PhonePe. |
| Processing | PySpark Structured Streaming | Handles high-throughput feature aggregation. |
| Storage | DuckDB + Parquet | OLAP engine — 100x faster than PostgreSQL for analytical queries. |
| Anomaly Detection | PyTorch Autoencoder | Unsupervised — no labels needed. Learns spend correlations across 7 categories. |
| Segmentation | K-Means | Interpretable clusters. Silhouette score validates k=5. |
| Diagnosis | XGBoost + SHAP | Tabular ML + explainability. Amex interviews ask about this specifically. |
| Experiment Tracking | MLflow | Full model lifecycle. Logs every training run with metrics. |
| Drift Monitoring | Evidently AI | Detects when live data distribution shifts from training data. |
| Agents | LangGraph | Multi-agent graph with conditional routing on confidence score. |
| LLM | Ollama (llama3) | Free, local, private. No API costs. |
| Backend | FastAPI | Async, auto-docs at /docs, Pydantic validation. |
| Dashboard | Streamlit + Plotly | ML-native, deployable, shows SHAP charts + LLM output. |
| Infra | Docker Compose | One-command startup for all services. |

---

## Model Selection Rationale

### PyTorch Autoencoder for Anomaly Detection
- **Why unsupervised**: No labelled anomaly data available (rare in production)
- **Why autoencoder over Isolation Forest**: Learns correlations between 7 spend categories simultaneously. When travel drops but dining is stable, the reconstruction error captures this inconsistency.
- **Threshold**: Set at 95th percentile of training reconstruction error → 5% false positive rate

### XGBoost for Spend Drop Diagnosis
- **Why XGBoost over neural network**: Tabular data with demographic features responds better to tree-based models. Interpretability via SHAP is critical for business use.
- **Why not logistic regression**: Non-linear interactions between age + income + city_type. A 22-year-old with low income in metro behaves differently from a 22-year-old with high income in tier2.
- **Metrics**: PR-AUC prioritised over ROC-AUC due to class imbalance (few customers actually drop spend)

### K-Means for Customer Segmentation
- **Why K-Means**: Simple, interpretable, fast. Business stakeholders can understand "5 clusters" with named profiles.
- **Why k=5**: Elbow method + silhouette score. Tested k=2..8.
- **Features scaled**: Critical — income (₹2L-200L) would dominate age (18-75) without StandardScaler.

### Safe GenAI Design
- LLM Narrative Agent only triggers when `anomaly_confidence > 0.75`
- Below threshold → escalates to human review queue
- Prevents hallucinated business narratives from reaching leadership

---

## Project Structure

```
spend_intelligence/
├── config/
│   └── settings.py          # All configuration in one place
├── src/
│   ├── kafka/
│   │   └── data_simulator.py    # Transaction generator + Kafka producer
│   ├── spark/
│   │   └── database.py          # DuckDB setup + SQL baselines
│   ├── ml/
│   │   ├── anomaly_detector.py  # PyTorch Autoencoder
│   │   └── segmentation_diagnosis.py  # K-Means + XGBoost + SHAP
│   ├── agents/
│   │   └── agent_pipeline.py    # LangGraph multi-agent system
│   ├── api/
│   │   └── main.py              # FastAPI backend
│   └── dashboard/
│       └── app.py               # Streamlit dashboard
├── data/
│   ├── raw/             # Parquet files (customers, transactions)
│   ├── processed/       # DuckDB database
│   └── models/          # Saved ML models + scalers
├── docker/
│   ├── docker-compose.yml
│   └── Dockerfile.python
├── tests/
├── requirements.txt
└── README.md
```

---

## Quick Start

### Option A — Full Docker Setup (recommended)

```bash
git clone https://github.com/yourname/spend-intelligence
cd spend_intelligence

# Start Kafka + all services
docker-compose -f docker/docker-compose.yml up -d

# With Ollama LLM (optional)
docker-compose -f docker/docker-compose.yml --profile with-llm up -d
```

### Option B — Local Python Setup

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2: Generate data**
```bash
python src/kafka/data_simulator.py --mode generate --anomaly
```

**Step 3: Set up database**
```bash
python src/spark/database.py
```

**Step 4: Train ML models**
```bash
python src/ml/anomaly_detector.py
python src/ml/segmentation_diagnosis.py
```

**Step 5: Start services** (3 terminals)
```bash
# Terminal 1 — API
uvicorn src.api.main:app --reload --port 8000

# Terminal 2 — Dashboard
streamlit run src/dashboard/app.py

# Terminal 3 — MLflow UI
mlflow ui --port 5000
```

**Step 6: Install Ollama (for narrative agent)**
```bash
# macOS/Linux
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull llama3
ollama serve
```

### Access Points
- **Dashboard:** http://localhost:8501
- **API Docs:** http://localhost:8000/docs
- **MLflow UI:** http://localhost:5000

---


> "I built a real-time spend intelligence system. Transactions stream through Kafka at 100/sec. PySpark computes 5-minute rolling features per customer segment and writes them to DuckDB. A PyTorch Autoencoder then scores each window — high reconstruction error means the current spend pattern doesn't match the historical norm. When an anomaly is detected with confidence above 0.75, a LangGraph multi-agent system kicks off: a Diagnosis Agent runs XGBoost with SHAP to find which customer segment drove the drop and why, then a Narrative Agent uses llama3 to write a plain-English business report — exactly like what an Amex analyst would produce for senior leadership."

**"Why I chose XGBoost over a neural network?"**
> "Tabular demographic data — age, income, credit score, city type — responds better to tree-based methods. Trees naturally capture non-linear interactions like 'Gen Z with low income in metro behaves differently than Gen Z with high income in tier2.' More importantly, XGBoost gives me SHAP values for every prediction. In a financial context, you can't just say 'the model flagged this customer' — you need to explain why. SHAP tells a business stakeholder that age_group=gen_z contributed 0.42 to the spend drop prediction."

**"What is safe GenAI design?"**
> "The Narrative Agent only runs when anomaly confidence exceeds 0.75. Below that, the system escalates to a human reviewer. LLMs can hallucinate convincing but wrong explanations — in a financial system, a fabricated narrative sent to senior leadership is dangerous. So we add a confidence gate. The LLM enhances the analyst's work, it doesn't replace human judgment on uncertain cases."

---

## Technologies Used

`Python 3.11` · `Apache Kafka` · `PySpark` · `DuckDB` · `PyTorch` · `XGBoost` · `SHAP` · `Scikit-learn` · `MLflow` · `Evidently AI` · `LangGraph` · `LangChain` · `Ollama (llama3)` · `FastAPI` · `Streamlit` · `Plotly` · `Docker`

---

*Built targeting internships at American Express · Razorpay · PhonePe · Goldman Sachs · CRED*

## What This Is
A production-grade financial spend anomaly detection system that:
- **Detects 12 different anomaly types** across transactions
- **Explains WHY** each anomaly happened (not just that it did)
- Uses **4 detection layers**: Statistical Rules + Isolation Forest + PyTorch Autoencoder + XGBoost
- Provides a **full interactive dashboard** with drill-downs by segment, category, city, channel

## Why This Architecture
| Model | Why Used |
|-------|----------|
| Statistical Rules | Fast, interpretable, catches threshold violations |
| Isolation Forest | Unsupervised — no labels needed, catches multi-dim outliers |
| PyTorch Autoencoder | Trained on normal-only data, reconstruction error = anomaly score |
| XGBoost | Supervised, best precision, provides feature importance for explanations |

**We don't pick one model — we ensemble all 4** because different anomalies need different detectors.

## Anomaly Types Detected
1. Category Collapse (e.g. Travel spend drops 60%)
2. Segment Spend Drop (e.g. GenZ spending falls)
3. Geographic Spike (e.g. unusual city concentration)
4. Merchant Concentration (fraud signal)
5. Night-Time Anomaly (2–5AM spike)
6. Velocity Attack (many small rapid txns)
7. High-Value Outlier (single huge transaction)
8. Credit Utilisation Surge
9. Channel Shift (online vs in-store flip)
10. Income-Spend Mismatch
11. Weekday Spend Spike (pattern reversal)
12. Boomer Segment Decline

## Setup & Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the dashboard
```bash
python dashboard/app.py
```

### Step 3 — Open browser
```
http://127.0.0.1:8050
```

## Dashboard Pages
| Page | What You'll See |
|------|----------------|
| Executive Overview | KPIs, spend timeline, anomaly distribution |
| Live Transaction Feed | Every flagged transaction with filter/sort |
| Anomaly Drill-Down | Pick any anomaly type — see full breakdown + explanations |
| Segment Intelligence | Baseline vs current heatmaps and comparison charts |
| Model Explainer | Feature importance, ensemble logic, model comparisons |

## Project Structure
```
spend_intel/
├── data/
│   └── generator.py      # Transaction data generator with 12 anomaly injections
├── engine/
│   └── detector.py       # 4-layer detection engine + explanation system
├── dashboard/
│   └── app.py            # Full Dash interactive frontend
└── requirements.txt
```

