#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import API_PORT, DUCKDB_PATH, MLFLOW_PORT, RAW_DIR, STREAMLIT_PORT  # noqa: E402
from src.agents.agent_pipeline import AgentPipeline  # noqa: E402
from src.kafka.data_simulator import generate_customers, generate_transactions, save_demo_data  # noqa: E402
from src.ml.anomaly_detector import detect_anomalies, train_autoencoder  # noqa: E402
from src.ml.segmentation_diagnosis import train_diagnosis_model, train_segmentation  # noqa: E402
from src.spark.database import compute_baselines, initialise_database, load_historical_data, refresh_realtime_windows  # noqa: E402


def banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def step_generate_data() -> None:
    banner("Step 1 - Generate synthetic customers, transactions, and scenarios")
    customers = generate_customers()
    transactions = generate_transactions(customers)
    save_demo_data(customers, transactions)
    print(f"Saved raw assets to {RAW_DIR}")


def step_build_database() -> None:
    banner("Step 2 - Build DuckDB tables and baseline features")
    initialise_database()
    load_historical_data()
    compute_baselines()
    refresh_realtime_windows()
    print(f"DuckDB ready at {DUCKDB_PATH}")


def step_train_models() -> None:
    banner("Step 3 - Train anomaly, segmentation, and diagnosis models")
    con = duckdb.connect(DUCKDB_PATH)
    train_autoencoder(con)
    train_segmentation(con)
    train_diagnosis_model(con)
    con.close()
    print("Model training complete")


def step_detect_alerts() -> None:
    banner("Step 4 - Scan for anomalies and seed alerts")
    con = duckdb.connect(DUCKDB_PATH)
    alerts = detect_anomalies(con, persist=True)
    con.close()
    print(f"Generated {len(alerts)} alerts")


def step_run_agent_preview() -> None:
    banner("Step 5 - Run the agent pipeline on the strongest alert")
    con = duckdb.connect(DUCKDB_PATH)
    row = con.execute(
        """
        SELECT
            alert_id,
            CAST(detected_at AS VARCHAR),
            category,
            anomaly_type,
            impacted_metric,
            direction,
            age_group,
            income_band,
            city_type,
            segment_key,
            anomaly_score,
            confidence,
            pct_delta
        FROM anomaly_alerts
        ORDER BY confidence DESC, anomaly_score DESC
        LIMIT 1
        """
    ).fetchone()
    con.close()

    if not row:
        print("No alert available for the preview run.")
        return

    alert = {
        "alert_id": row[0],
        "detected_at": row[1],
        "category": row[2],
        "anomaly_type": row[3],
        "impacted_metric": row[4],
        "direction": row[5],
        "age_group": row[6],
        "income_band": row[7],
        "city_type": row[8],
        "segment_key": row[9],
        "anomaly_score": row[10],
        "confidence": row[11],
        "pct_delta": row[12],
    }
    result = AgentPipeline().run(alert)
    print(f"Pipeline status: {result['pipeline_status']}")
    if result.get("narrative"):
        print("\nNarrative preview:\n")
        print(result["narrative"])


def print_run_commands() -> None:
    banner("Step 6 - Start the interactive interface")
    print("Run these in separate terminals from the project root:\n")
    print(f"1. API      : uvicorn src.api.main:app --reload --port {API_PORT}")
    print(f"2. Dashboard: streamlit run src/dashboard/app.py --server.port {STREAMLIT_PORT}")
    print(f"3. MLflow   : mlflow ui --port {MLFLOW_PORT}")
    print("\nOptional:")
    print("4. Ollama   : ollama serve")
    print("             ollama pull llama3")
    print("\nThen open:")
    print(f"- API docs  : http://localhost:{API_PORT}/docs")
    print(f"- Dashboard : http://localhost:{STREAMLIT_PORT}")
    print(f"- MLflow    : http://localhost:{MLFLOW_PORT}")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end setup for the spend intelligence project")
    parser.add_argument("--skip-data", action="store_true", help="Reuse existing raw data and database")
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing trained models")
    parser.add_argument("--skip-agent-preview", action="store_true", help="Skip the sample agent pipeline run")
    args = parser.parse_args()

    if not args.skip_data:
        step_generate_data()
        step_build_database()

    if not args.skip_train:
        step_train_models()

    step_detect_alerts()

    if not args.skip_agent_preview:
        step_run_agent_preview()

    print_run_commands()


if __name__ == "__main__":
    main()
