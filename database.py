import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import (  # noqa: E402
    BASELINE_LOOKBACK_DAYS,
    DUCKDB_PATH,
    PROCESSED_DIR,
    RAW_DIR,
    RECENT_WINDOW_DAYS,
    SEGMENT_COLUMNS,
)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(DUCKDB_PATH, read_only=read_only)


def initialise_database() -> None:
    con = get_connection()

    for table in [
        "narrative_reports",
        "diagnostic_reports",
        "anomaly_alerts",
        "realtime_windows",
        "spend_baselines",
        "scenario_catalog",
        "transactions",
        "customers",
    ]:
        con.execute(f"DROP TABLE IF EXISTS {table}")

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id VARCHAR PRIMARY KEY,
            age INTEGER,
            age_group VARCHAR,
            income_lakhs DOUBLE,
            income_band VARCHAR,
            credit_score INTEGER,
            city VARCHAR,
            city_type VARCHAR,
            tenure_months INTEGER,
            card_tier VARCHAR,
            signup_date VARCHAR
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id VARCHAR PRIMARY KEY,
            customer_id VARCHAR,
            age_group VARCHAR,
            income_band VARCHAR,
            city_type VARCHAR,
            card_tier VARCHAR,
            credit_score INTEGER,
            category VARCHAR,
            amount DOUBLE,
            timestamp TIMESTAMP,
            scenario_name VARCHAR,
            is_scenario_period INTEGER DEFAULT 0
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS scenario_catalog (
            scenario_name VARCHAR PRIMARY KEY,
            title VARCHAR,
            category VARCHAR,
            direction VARCHAR,
            impacted_metric VARCHAR,
            recent_days INTEGER,
            count_multiplier DOUBLE,
            amount_multiplier DOUBLE,
            segment_filters VARCHAR,
            business_story VARCHAR
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS spend_baselines (
            category VARCHAR,
            age_group VARCHAR,
            income_band VARCHAR,
            city_type VARCHAR,
            avg_total_amount DOUBLE,
            std_total_amount DOUBLE,
            avg_transaction_count DOUBLE,
            std_transaction_count DOUBLE,
            avg_avg_ticket DOUBLE,
            std_avg_ticket DOUBLE,
            lookback_days INTEGER,
            baseline_end_date DATE,
            PRIMARY KEY (category, age_group, income_band, city_type, baseline_end_date)
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS realtime_windows (
            window_start TIMESTAMP,
            window_end TIMESTAMP,
            category VARCHAR,
            age_group VARCHAR,
            income_band VARCHAR,
            city_type VARCHAR,
            total_amount DOUBLE,
            transaction_count INTEGER,
            avg_ticket DOUBLE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (window_start, category, age_group, income_band, city_type)
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS anomaly_alerts (
            alert_id VARCHAR PRIMARY KEY,
            detected_at TIMESTAMP,
            category VARCHAR,
            anomaly_type VARCHAR,
            impacted_metric VARCHAR,
            direction VARCHAR,
            age_group VARCHAR,
            income_band VARCHAR,
            city_type VARCHAR,
            segment_key VARCHAR,
            anomaly_score DOUBLE,
            confidence DOUBLE,
            z_score DOUBLE,
            spend_current DOUBLE,
            spend_baseline DOUBLE,
            transaction_count_current DOUBLE,
            transaction_count_baseline DOUBLE,
            avg_ticket_current DOUBLE,
            avg_ticket_baseline DOUBLE,
            pct_delta DOUBLE,
            evidence_json VARCHAR,
            status VARCHAR DEFAULT 'new',
            human_review BOOLEAN DEFAULT FALSE
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS diagnostic_reports (
            report_id VARCHAR PRIMARY KEY,
            alert_id VARCHAR,
            created_at TIMESTAMP,
            top_segment VARCHAR,
            impacted_customers INTEGER,
            confidence DOUBLE,
            summary_json VARCHAR
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS narrative_reports (
            narrative_id VARCHAR PRIMARY KEY,
            alert_id VARCHAR,
            report_id VARCHAR,
            created_at TIMESTAMP,
            narrative_text VARCHAR,
            model_used VARCHAR,
            word_count INTEGER
        )
        """
    )

    con.close()


def load_historical_data(
    customers_parquet: str | None = None,
    transactions_parquet: str | None = None,
    scenario_parquet: str | None = None,
) -> None:
    customers_parquet = customers_parquet or str(RAW_DIR / "customers.parquet")
    transactions_parquet = transactions_parquet or str(RAW_DIR / "transactions.parquet")
    scenario_parquet = scenario_parquet or str(RAW_DIR / "scenario_catalog.parquet")

    con = get_connection()
    con.execute("DELETE FROM customers")
    con.execute("DELETE FROM transactions")
    con.execute("DELETE FROM scenario_catalog")

    con.execute(
        f"""
        INSERT INTO customers
        SELECT * FROM read_parquet('{customers_parquet}')
        """
    )

    con.execute(
        f"""
        INSERT INTO transactions
        SELECT
            transaction_id,
            customer_id,
            age_group,
            income_band,
            city_type,
            card_tier,
            credit_score,
            category,
            amount,
            CAST(timestamp AS TIMESTAMP) AS timestamp,
            scenario_name,
            is_scenario_period
        FROM read_parquet('{transactions_parquet}')
        """
    )

    scenario_df = pd.read_parquet(scenario_parquet).copy()

    def _serialise_filters(value):
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            cleaned = {
                key: list(item) if isinstance(item, (list, tuple, np.ndarray, pd.Series)) else item
                for key, item in value.items()
            }
            return json.dumps(cleaned)
        return json.dumps(value)

    scenario_df["segment_filters"] = scenario_df["segment_filters"].apply(_serialise_filters)
    con.register("scenario_df", scenario_df)
    con.execute(
        """
        INSERT INTO scenario_catalog
        SELECT
            name AS scenario_name,
            title,
            category,
            direction,
            impacted_metric,
            recent_days,
            count_multiplier,
            amount_multiplier,
            segment_filters,
            business_story
        FROM scenario_df
        """
    )
    con.unregister("scenario_df")
    con.close()


def compute_baselines() -> None:
    con = get_connection()
    con.execute("DELETE FROM spend_baselines")

    con.execute(
        f"""
        INSERT INTO spend_baselines
        WITH daily AS (
            SELECT
                DATE_TRUNC('day', timestamp) AS day,
                category,
                age_group,
                income_band,
                city_type,
                SUM(amount) AS total_amount,
                COUNT(*) AS transaction_count,
                AVG(amount) AS avg_ticket
            FROM transactions
            WHERE
                timestamp >= CURRENT_TIMESTAMP - INTERVAL '{BASELINE_LOOKBACK_DAYS + RECENT_WINDOW_DAYS} days'
                AND timestamp < CURRENT_TIMESTAMP - INTERVAL '{RECENT_WINDOW_DAYS} days'
            GROUP BY 1, 2, 3, 4, 5
        )
        SELECT
            category,
            age_group,
            income_band,
            city_type,
            AVG(total_amount) AS avg_total_amount,
            COALESCE(STDDEV_SAMP(total_amount), 0) AS std_total_amount,
            AVG(transaction_count) AS avg_transaction_count,
            COALESCE(STDDEV_SAMP(transaction_count), 0) AS std_transaction_count,
            AVG(avg_ticket) AS avg_avg_ticket,
            COALESCE(STDDEV_SAMP(avg_ticket), 0) AS std_avg_ticket,
            {BASELINE_LOOKBACK_DAYS} AS lookback_days,
            CURRENT_DATE AS baseline_end_date
        FROM daily
        GROUP BY 1, 2, 3, 4
        """
    )
    con.close()


def refresh_realtime_windows() -> None:
    con = get_connection()
    con.execute("DELETE FROM realtime_windows")
    con.execute(
        f"""
        INSERT INTO realtime_windows (
            window_start, window_end, category, age_group, income_band, city_type,
            total_amount, transaction_count, avg_ticket
        )
        SELECT
            CURRENT_TIMESTAMP - INTERVAL '{RECENT_WINDOW_DAYS} days' AS window_start,
            CURRENT_TIMESTAMP AS window_end,
            category,
            age_group,
            income_band,
            city_type,
            SUM(amount) AS total_amount,
            COUNT(*) AS transaction_count,
            AVG(amount) AS avg_ticket
        FROM transactions
        WHERE timestamp >= CURRENT_TIMESTAMP - INTERVAL '{RECENT_WINDOW_DAYS} days'
        GROUP BY 3, 4, 5, 6
        """
    )
    con.close()


def quick_explore() -> None:
    con = get_connection(read_only=True)
    query = f"""
        SELECT
            category,
            age_group,
            income_band,
            city_type,
            ROUND(SUM(amount), 2) AS spend,
            COUNT(*) AS txns
        FROM transactions
        WHERE timestamp >= CURRENT_TIMESTAMP - INTERVAL '{RECENT_WINDOW_DAYS} days'
        GROUP BY 1, 2, 3, 4
        ORDER BY spend DESC
        LIMIT 10
    """
    print(con.execute(query).df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    initialise_database()
    load_historical_data()
    compute_baselines()
    refresh_realtime_windows()
    quick_explore()
