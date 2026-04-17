import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import (  # noqa: E402
    ANOMALY_CONFIDENCE_THRESHOLD,
    AUTOENCODER_BATCH_SIZE,
    AUTOENCODER_EPOCHS,
    AUTOENCODER_LATENT_DIM,
    BASELINE_LOOKBACK_DAYS,
    DUCKDB_PATH,
    EXPERIMENT_NAME,
    MAX_ALERTS_TO_KEEP,
    MIN_SEGMENT_BASELINE_SPEND,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    RANDOM_STATE,
    RECENT_WINDOW_DAYS,
    SEGMENT_COLUMNS,
    SPEND_CATEGORIES,
)

MODELS_DIR.mkdir(parents=True, exist_ok=True)
torch.manual_seed(RANDOM_STATE)


class SpendAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = AUTOENCODER_LATENT_DIM) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.ReLU(),
            nn.Linear(24, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 24),
            nn.ReLU(),
            nn.Linear(24, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))

    def reconstruction_error(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.forward(inputs)
            return torch.mean((inputs - outputs) ** 2, dim=1)


def _segment_key(df: pd.DataFrame) -> pd.Series:
    return df[SEGMENT_COLUMNS].astype(str).agg(" | ".join, axis=1)


def build_segment_daily_matrix(con) -> pd.DataFrame:
    daily = con.execute(
        f"""
        SELECT
            DATE_TRUNC('day', timestamp) AS day,
            age_group,
            income_band,
            city_type,
            category,
            SUM(amount) AS total_amount
        FROM transactions
        WHERE timestamp >= CURRENT_TIMESTAMP - INTERVAL '{BASELINE_LOOKBACK_DAYS + RECENT_WINDOW_DAYS} days'
        GROUP BY 1, 2, 3, 4, 5
        """
    ).df()

    if daily.empty:
        return daily

    pivot = daily.pivot_table(
        index=["day"] + SEGMENT_COLUMNS,
        columns="category",
        values="total_amount",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()

    for category in SPEND_CATEGORIES:
        if category not in pivot.columns:
            pivot[category] = 0.0

    pivot["segment_key"] = _segment_key(pivot)
    return pivot[["day", "segment_key"] + SEGMENT_COLUMNS + SPEND_CATEGORIES]


def train_autoencoder(con) -> tuple[SpendAutoencoder, object, float]:
    matrix = build_segment_daily_matrix(con)
    if matrix.empty:
        raise ValueError("No transaction history found for autoencoder training.")

    train_df = matrix[matrix["day"] < pd.Timestamp.now().normalize() - pd.Timedelta(days=RECENT_WINDOW_DAYS)].copy()
    features = train_df[SPEND_CATEGORIES].to_numpy(dtype=np.float32)

    scaler = joblib.load(MODELS_DIR / "autoencoder_scaler.pkl") if (MODELS_DIR / "autoencoder_scaler.pkl").exists() else None
    if scaler is None:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)
    else:
        scaled = scaler.fit_transform(features)

    tensor = torch.tensor(scaled, dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=AUTOENCODER_BATCH_SIZE, shuffle=True)
    model = SpendAutoencoder(input_dim=len(SPEND_CATEGORIES))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="autoencoder_training"):
        mlflow.log_params(
            {
                "model_type": "autoencoder",
                "input_dim": len(SPEND_CATEGORIES),
                "latent_dim": AUTOENCODER_LATENT_DIM,
                "epochs": AUTOENCODER_EPOCHS,
                "batch_size": AUTOENCODER_BATCH_SIZE,
                "training_rows": len(train_df),
            }
        )

        for epoch in range(AUTOENCODER_EPOCHS):
            total_loss = 0.0
            model.train()
            for (batch,) in loader:
                optimizer.zero_grad()
                reconstructed = model(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            mlflow.log_metric("train_loss", total_loss / max(len(loader), 1), step=epoch)

        model.eval()
        errors = model.reconstruction_error(tensor).numpy()
        threshold = float(np.percentile(errors, 95))

        torch.save(model.state_dict(), MODELS_DIR / "autoencoder.pt")
        joblib.dump(scaler, MODELS_DIR / "autoencoder_scaler.pkl")
        (MODELS_DIR / "autoencoder_threshold.json").write_text(
            json.dumps({"threshold": threshold, "features": SPEND_CATEGORIES}, indent=2),
            encoding="utf-8",
        )

        mlflow.log_metric("anomaly_threshold", threshold)

    return model, scaler, threshold


def _safe_zscore(current: float, mean: float, std: float) -> float:
    denominator = max(std, mean * 0.10, 1.0)
    return float((current - mean) / denominator)


def _recent_rollup(con) -> pd.DataFrame:
    current = con.execute(
        f"""
        SELECT
            category,
            age_group,
            income_band,
            city_type,
            SUM(amount) AS spend_current,
            COUNT(*) AS transaction_count_current,
            AVG(amount) AS avg_ticket_current
        FROM transactions
        WHERE timestamp >= CURRENT_TIMESTAMP - INTERVAL '{RECENT_WINDOW_DAYS} days'
        GROUP BY 1, 2, 3, 4
        """
    ).df()

    baselines = con.execute(
        """
        SELECT
            category,
            age_group,
            income_band,
            city_type,
            avg_total_amount AS spend_baseline,
            std_total_amount,
            avg_transaction_count AS transaction_count_baseline,
            std_transaction_count,
            avg_avg_ticket AS avg_ticket_baseline,
            std_avg_ticket
        FROM spend_baselines
        """
    ).df()

    merged = current.merge(baselines, on=["category", "age_group", "income_band", "city_type"], how="inner")
    if merged.empty:
        return merged

    merged["segment_key"] = _segment_key(merged)
    merged["spend_z"] = merged.apply(lambda row: _safe_zscore(row["spend_current"], row["spend_baseline"], row["std_total_amount"]), axis=1)
    merged["txn_z"] = merged.apply(
        lambda row: _safe_zscore(row["transaction_count_current"], row["transaction_count_baseline"], row["std_transaction_count"]),
        axis=1,
    )
    merged["ticket_z"] = merged.apply(
        lambda row: _safe_zscore(row["avg_ticket_current"], row["avg_ticket_baseline"], row["std_avg_ticket"]),
        axis=1,
    )
    merged["spend_pct_delta"] = (merged["spend_current"] - merged["spend_baseline"]) / merged["spend_baseline"].clip(lower=1.0)
    merged["txn_pct_delta"] = (
        (merged["transaction_count_current"] - merged["transaction_count_baseline"])
        / merged["transaction_count_baseline"].clip(lower=1.0)
    )
    merged["ticket_pct_delta"] = (
        (merged["avg_ticket_current"] - merged["avg_ticket_baseline"]) / merged["avg_ticket_baseline"].clip(lower=1.0)
    )
    return merged


def _load_autoencoder() -> tuple[SpendAutoencoder, object, float]:
    model = SpendAutoencoder(input_dim=len(SPEND_CATEGORIES))
    model.load_state_dict(torch.load(MODELS_DIR / "autoencoder.pt", map_location="cpu"))
    model.eval()
    scaler = joblib.load(MODELS_DIR / "autoencoder_scaler.pkl")
    threshold_payload = json.loads((MODELS_DIR / "autoencoder_threshold.json").read_text(encoding="utf-8"))
    return model, scaler, float(threshold_payload["threshold"])


def _segment_level_scores(con, model: SpendAutoencoder, scaler, threshold: float) -> pd.DataFrame:
    matrix = build_segment_daily_matrix(con)
    if matrix.empty:
        return matrix

    recent_cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=RECENT_WINDOW_DAYS)
    recent_matrix = matrix[matrix["day"] >= recent_cutoff].copy()
    current = recent_matrix.groupby(["segment_key"] + SEGMENT_COLUMNS, as_index=False)[SPEND_CATEGORIES].sum()
    scaled = scaler.transform(current[SPEND_CATEGORIES].to_numpy(dtype=np.float32))
    errors = model.reconstruction_error(torch.tensor(scaled, dtype=torch.float32)).numpy()
    current["reconstruction_error"] = errors
    current["segment_anomaly_ratio"] = current["reconstruction_error"] / max(threshold, 1e-6)
    return current[["segment_key"] + SEGMENT_COLUMNS + ["reconstruction_error", "segment_anomaly_ratio"]]


@dataclass
class AlertDecision:
    anomaly_type: str
    impacted_metric: str
    direction: str
    pct_delta: float
    z_score: float


def classify_alert(row: pd.Series) -> AlertDecision | None:
    candidates = [
        ("total_amount", row["spend_pct_delta"], row["spend_z"]),
        ("transaction_count", row["txn_pct_delta"], row["txn_z"]),
        ("avg_ticket", row["ticket_pct_delta"], row["ticket_z"]),
    ]
    candidates.sort(key=lambda item: abs(item[1]) + abs(item[2]) / 5.0, reverse=True)

    metric, pct_delta, z_score = candidates[0]
    if row["spend_baseline"] < MIN_SEGMENT_BASELINE_SPEND:
        return None

    if metric == "total_amount":
        if pct_delta <= -0.30:
            return AlertDecision("spend_drop", metric, "drop", float(pct_delta), float(z_score))
        if pct_delta >= 0.35:
            return AlertDecision("spend_spike", metric, "spike", float(pct_delta), float(z_score))
        return None

    if metric == "transaction_count":
        if pct_delta <= -0.30:
            return AlertDecision("volume_collapse", metric, "drop", float(pct_delta), float(z_score))
        if pct_delta >= 0.30:
            return AlertDecision("volume_surge", metric, "spike", float(pct_delta), float(z_score))
        return None

    if pct_delta <= -0.25:
        return AlertDecision("avg_ticket_drop", metric, "drop", float(pct_delta), float(z_score))
    if pct_delta >= 0.25:
        return AlertDecision("avg_ticket_spike", metric, "spike", float(pct_delta), float(z_score))
    return None


def detect_anomalies(con, persist: bool = True, limit: int = MAX_ALERTS_TO_KEEP) -> pd.DataFrame:
    model, scaler, threshold = _load_autoencoder()
    rollup = _recent_rollup(con)
    if rollup.empty:
        return rollup

    segment_scores = _segment_level_scores(con, model, scaler, threshold)
    rollup = rollup.merge(segment_scores, on=["segment_key"] + SEGMENT_COLUMNS, how="left")
    rollup["segment_anomaly_ratio"] = rollup["segment_anomaly_ratio"].fillna(0.0)

    alerts: list[dict[str, object]] = []
    for row in rollup.to_dict("records"):
        decision = classify_alert(pd.Series(row))
        if decision is None:
            continue

        signal_strength = abs(decision.pct_delta) + min(abs(decision.z_score) / 3.0, 1.5)
        combined = 0.6 * signal_strength + 0.4 * min(float(row["segment_anomaly_ratio"]), 2.0)
        confidence = float(1.0 / (1.0 + np.exp(-2.5 * (combined - 1.0))))
        anomaly_score = float(min(combined / 2.5, 1.0))
        evidence = {
            "metric": decision.impacted_metric,
            "direction": decision.direction,
            "spend_pct_delta": round(float(row["spend_pct_delta"]), 4),
            "txn_pct_delta": round(float(row["txn_pct_delta"]), 4),
            "ticket_pct_delta": round(float(row["ticket_pct_delta"]), 4),
            "spend_z": round(float(row["spend_z"]), 3),
            "txn_z": round(float(row["txn_z"]), 3),
            "ticket_z": round(float(row["ticket_z"]), 3),
            "segment_anomaly_ratio": round(float(row["segment_anomaly_ratio"]), 3),
        }
        alerts.append(
            {
                "alert_id": f"ALT_{uuid.uuid4().hex[:8].upper()}",
                "detected_at": pd.Timestamp.utcnow(),
                "category": row["category"],
                "anomaly_type": decision.anomaly_type,
                "impacted_metric": decision.impacted_metric,
                "direction": decision.direction,
                "age_group": row["age_group"],
                "income_band": row["income_band"],
                "city_type": row["city_type"],
                "segment_key": row["segment_key"],
                "anomaly_score": round(anomaly_score, 4),
                "confidence": round(confidence, 4),
                "z_score": round(decision.z_score, 4),
                "spend_current": round(float(row["spend_current"]), 2),
                "spend_baseline": round(float(row["spend_baseline"]), 2),
                "transaction_count_current": round(float(row["transaction_count_current"]), 2),
                "transaction_count_baseline": round(float(row["transaction_count_baseline"]), 2),
                "avg_ticket_current": round(float(row["avg_ticket_current"]), 2),
                "avg_ticket_baseline": round(float(row["avg_ticket_baseline"]), 2),
                "pct_delta": round(decision.pct_delta, 4),
                "evidence_json": json.dumps(evidence),
                "status": "new",
                "human_review": confidence < ANOMALY_CONFIDENCE_THRESHOLD,
            }
        )

    alerts_df = pd.DataFrame(alerts)
    if alerts_df.empty:
        return alerts_df

    alerts_df = alerts_df.sort_values(["confidence", "anomaly_score"], ascending=False).head(limit).reset_index(drop=True)

    if persist:
        con.execute("DELETE FROM anomaly_alerts")
        con.register("alerts_df", alerts_df)
        con.execute(
            """
            INSERT INTO anomaly_alerts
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
            FROM alerts_df
            """
        )
        con.unregister("alerts_df")

    return alerts_df


class AnomalyDetector:
    def __init__(self) -> None:
        self.model, self.scaler, self.threshold = _load_autoencoder()

    def scan(self, con, persist: bool = True, limit: int = MAX_ALERTS_TO_KEEP) -> pd.DataFrame:
        return detect_anomalies(con, persist=persist, limit=limit)


if __name__ == "__main__":
    import duckdb

    connection = duckdb.connect(DUCKDB_PATH)
    train_autoencoder(connection)
    alerts = detect_anomalies(connection, persist=True)
    print(alerts.head(10).to_string(index=False) if not alerts.empty else "No anomalies detected.")
    connection.close()
