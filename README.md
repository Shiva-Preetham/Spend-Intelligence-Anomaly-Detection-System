# Spend Intelligence — Anomaly Detection System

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

