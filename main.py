import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import duckdb
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import API_HOST, API_PORT, ANOMALY_CONFIDENCE_THRESHOLD, DUCKDB_PATH, MODELS_DIR  # noqa: E402

app = FastAPI(
    title="Customer Spend Intelligence API",
    description="Customer spend anomaly detection with agentic diagnosis and narrative generation.",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def get_db(read_only: bool = True):
    return duckdb.connect(DUCKDB_PATH, read_only=read_only)


class TriggerRequest(BaseModel):
    alert_id: str
    force: bool = False


class RefreshRequest(BaseModel):
    limit: int = 80


@app.get("/health")
def health_check() -> dict[str, Any]:
    con = get_db()
    try:
        n_alerts = con.execute("SELECT COUNT(*) FROM anomaly_alerts").fetchone()[0]
        n_reports = con.execute("SELECT COUNT(*) FROM diagnostic_reports").fetchone()[0]
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "db": "connected",
            "n_alerts": n_alerts,
            "n_reports": n_reports,
            "models_ready": (MODELS_DIR / "autoencoder.pt").exists() and (MODELS_DIR / "xgboost_diagnosis.pkl").exists(),
        }
    finally:
        con.close()


@app.get("/scenarios")
def get_scenarios() -> list[dict[str, Any]]:
    con = get_db()
    rows = con.execute(
        """
        SELECT
            scenario_name,
            title,
            category,
            direction,
            impacted_metric,
            recent_days,
            segment_filters,
            business_story
        FROM scenario_catalog
        ORDER BY scenario_name
        """
    ).fetchall()
    con.close()
    return [
        {
            "scenario_name": row[0],
            "title": row[1],
            "category": row[2],
            "direction": row[3],
            "impacted_metric": row[4],
            "recent_days": row[5],
            "segment_filters": json.loads(row[6]),
            "business_story": row[7],
        }
        for row in rows
    ]


@app.get("/anomalies")
def get_anomalies(
    limit: int = 30,
    category: Optional[str] = None,
    anomaly_type: Optional[str] = None,
    human_review: Optional[bool] = None,
) -> list[dict[str, Any]]:
    where: list[str] = []
    if category:
        where.append(f"category = '{category}'")
    if anomaly_type:
        where.append(f"anomaly_type = '{anomaly_type}'")
    if human_review is not None:
        where.append(f"human_review = {'TRUE' if human_review else 'FALSE'}")

    where_sql = "WHERE " + " AND ".join(where) if where else ""
    con = get_db()
    rows = con.execute(
        f"""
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
            z_score,
            spend_current,
            spend_baseline,
            transaction_count_current,
            transaction_count_baseline,
            avg_ticket_current,
            avg_ticket_baseline,
            pct_delta,
            evidence_json,
            status,
            human_review
        FROM anomaly_alerts
        {where_sql}
        ORDER BY confidence DESC, anomaly_score DESC, detected_at DESC
        LIMIT {limit}
        """
    ).fetchall()
    con.close()

    return [
        {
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
            "z_score": row[12],
            "spend_current": row[13],
            "spend_baseline": row[14],
            "transaction_count_current": row[15],
            "transaction_count_baseline": row[16],
            "avg_ticket_current": row[17],
            "avg_ticket_baseline": row[18],
            "pct_delta": row[19],
            "evidence": json.loads(row[20]) if row[20] else {},
            "status": row[21],
            "human_review": row[22],
        }
        for row in rows
    ]


@app.get("/diagnosis/{alert_id}")
def get_diagnosis(alert_id: str) -> dict[str, Any]:
    con = get_db()
    row = con.execute(
        """
        SELECT
            report_id,
            alert_id,
            CAST(created_at AS VARCHAR),
            top_segment,
            impacted_customers,
            confidence,
            summary_json
        FROM diagnostic_reports
        WHERE alert_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        [alert_id],
    ).fetchone()
    con.close()
    if not row:
        raise HTTPException(status_code=404, detail=f"No diagnosis found for {alert_id}")

    payload = json.loads(row[6]) if row[6] else {}
    payload.update(
        {
            "report_id": row[0],
            "alert_id": row[1],
            "created_at": row[2],
            "top_segment": row[3],
            "impacted_customers": row[4],
            "confidence": row[5],
        }
    )
    return payload


@app.get("/narrative/{alert_id}")
def get_narrative(alert_id: str) -> dict[str, Any]:
    con = get_db()
    row = con.execute(
        """
        SELECT
            narrative_id,
            CAST(created_at AS VARCHAR),
            narrative_text,
            model_used,
            word_count
        FROM narrative_reports
        WHERE alert_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        [alert_id],
    ).fetchone()
    con.close()
    if not row:
        raise HTTPException(status_code=404, detail=f"No narrative found for {alert_id}")
    return {
        "narrative_id": row[0],
        "created_at": row[1],
        "narrative": row[2],
        "model": row[3],
        "word_count": row[4],
    }


@app.get("/spend/overview")
def get_spend_overview(days: int = 30) -> list[dict[str, Any]]:
    con = get_db()
    rows = con.execute(
        f"""
        SELECT
            category,
            age_group,
            income_band,
            city_type,
            ROUND(SUM(amount), 2) AS total_spend,
            COUNT(*) AS n_transactions,
            ROUND(AVG(amount), 2) AS avg_amount
        FROM transactions
        WHERE timestamp >= CURRENT_TIMESTAMP - INTERVAL '{days} days'
        GROUP BY 1, 2, 3, 4
        ORDER BY total_spend DESC
        """
    ).fetchall()
    con.close()
    return [
        {
            "category": row[0],
            "age_group": row[1],
            "income_band": row[2],
            "city_type": row[3],
            "total_spend": row[4],
            "n_transactions": row[5],
            "avg_amount": row[6],
        }
        for row in rows
    ]


@app.get("/spend/trend")
def get_spend_trend(
    category: str = "travel",
    age_group: Optional[str] = None,
    income_band: Optional[str] = None,
    days: int = 60,
) -> list[dict[str, Any]]:
    filters = [f"category = '{category}'"]
    if age_group:
        filters.append(f"age_group = '{age_group}'")
    if income_band:
        filters.append(f"income_band = '{income_band}'")

    con = get_db()
    rows = con.execute(
        f"""
        SELECT
            DATE_TRUNC('day', timestamp) AS day,
            ROUND(SUM(amount), 2) AS spend,
            COUNT(*) AS transactions
        FROM transactions
        WHERE {' AND '.join(filters)}
          AND timestamp >= CURRENT_TIMESTAMP - INTERVAL '{days} days'
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    con.close()
    return [{"date": str(row[0]), "spend": row[1], "transactions": row[2]} for row in rows]


@app.get("/segments")
def get_segments() -> list[dict[str, Any]]:
    segments_path = MODELS_DIR / "customer_segments.parquet"
    if not segments_path.exists():
        raise HTTPException(status_code=404, detail="Customer segmentation has not been trained yet.")

    con = get_db()
    rows = con.execute(
        """
        SELECT
            s.cluster_id,
            s.cluster_name,
            COUNT(*) AS n_customers,
            ROUND(AVG(c.age), 1) AS avg_age,
            ROUND(AVG(c.income_lakhs), 1) AS avg_income,
            ROUND(AVG(c.credit_score), 0) AS avg_credit_score
        FROM read_parquet(?) s
        JOIN customers c USING (customer_id)
        GROUP BY 1, 2
        ORDER BY 1
        """,
        [str(segments_path)],
    ).fetchall()
    con.close()
    return [
        {
            "cluster_id": row[0],
            "cluster_name": row[1],
            "n_customers": row[2],
            "avg_age": row[3],
            "avg_income": row[4],
            "avg_credit_score": row[5],
        }
        for row in rows
    ]


@app.get("/spend/realtime")
def get_realtime_windows(limit: int = 40) -> list[dict[str, Any]]:
    con = get_db()
    rows = con.execute(
        f"""
        SELECT
            CAST(window_start AS VARCHAR),
            CAST(window_end AS VARCHAR),
            category,
            age_group,
            income_band,
            city_type,
            total_amount,
            transaction_count,
            avg_ticket
        FROM realtime_windows
        ORDER BY total_amount DESC
        LIMIT {limit}
        """
    ).fetchall()
    con.close()
    return [
        {
            "window_start": row[0],
            "window_end": row[1],
            "category": row[2],
            "age_group": row[3],
            "income_band": row[4],
            "city_type": row[5],
            "total_amount": row[6],
            "transaction_count": row[7],
            "avg_ticket": row[8],
        }
        for row in rows
    ]


@app.post("/refresh-alerts")
def refresh_alerts(req: RefreshRequest) -> dict[str, Any]:
    from src.ml.anomaly_detector import detect_anomalies
    from src.spark.database import compute_baselines, refresh_realtime_windows

    con = duckdb.connect(DUCKDB_PATH)
    compute_baselines()
    refresh_realtime_windows()
    alerts = detect_anomalies(con, persist=True, limit=req.limit)
    con.close()
    return {
        "status": "ok",
        "generated_alerts": int(len(alerts)),
        "high_confidence_alerts": int((alerts["confidence"] >= ANOMALY_CONFIDENCE_THRESHOLD).sum()) if not alerts.empty else 0,
    }


@app.post("/trigger-analysis")
def trigger_analysis(req: TriggerRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    con = duckdb.connect(DUCKDB_PATH, read_only=True)
    row = con.execute(
        """
        SELECT
            alert_id,
            detected_at,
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
        WHERE alert_id = ?
        """,
        [req.alert_id],
    ).fetchone()
    con.close()
    if not row:
        raise HTTPException(status_code=404, detail=f"Alert {req.alert_id} not found")

    alert = {
        "alert_id": row[0],
        "detected_at": str(row[1]),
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

    if not req.force and alert["confidence"] < ANOMALY_CONFIDENCE_THRESHOLD:
        return {
            "status": "skipped",
            "reason": f"Confidence {alert['confidence']:.2f} is below {ANOMALY_CONFIDENCE_THRESHOLD:.2f}",
        }

    def _run_pipeline():
        from src.agents.agent_pipeline import AgentPipeline

        AgentPipeline().run(alert)

    background_tasks.add_task(_run_pipeline)
    return {"status": "processing", "alert_id": req.alert_id}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
