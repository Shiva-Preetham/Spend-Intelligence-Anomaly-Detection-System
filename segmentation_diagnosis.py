import json
import sys
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import (  # noqa: E402
    DIAGNOSIS_CATEGORICALS,
    DUCKDB_PATH,
    EXPERIMENT_NAME,
    MAX_ALERTS_TO_KEEP,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    N_CLUSTERS,
    RANDOM_STATE,
    RECENT_WINDOW_DAYS,
    SEGMENT_COLUMNS,
    SPEND_CATEGORIES,
)

MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_NAMES = {
    0: "Emerging urban spenders",
    1: "High-value lifestyle users",
    2: "Stable family wallet",
    3: "Affluent travel-heavy customers",
    4: "Essentials-focused value seekers",
}


def _build_customer_features(con) -> pd.DataFrame:
    df = con.execute(
        """
        SELECT
            c.customer_id,
            c.age,
            c.age_group,
            c.income_lakhs,
            c.income_band,
            c.credit_score,
            c.city_type,
            c.tenure_months,
            c.card_tier,
            AVG(CASE WHEN t.category = 'travel' THEN t.amount ELSE 0 END) AS avg_travel,
            AVG(CASE WHEN t.category = 'dining' THEN t.amount ELSE 0 END) AS avg_dining,
            AVG(CASE WHEN t.category = 'groceries' THEN t.amount ELSE 0 END) AS avg_groceries,
            AVG(CASE WHEN t.category = 'entertainment' THEN t.amount ELSE 0 END) AS avg_entertainment,
            AVG(CASE WHEN t.category = 'healthcare' THEN t.amount ELSE 0 END) AS avg_healthcare,
            AVG(CASE WHEN t.category = 'shopping' THEN t.amount ELSE 0 END) AS avg_shopping,
            AVG(CASE WHEN t.category = 'utilities' THEN t.amount ELSE 0 END) AS avg_utilities,
            COUNT(*) / GREATEST(DATEDIFF('day', MIN(t.timestamp), MAX(t.timestamp)) / 30.0, 1) AS txn_per_month,
            COALESCE(STDDEV_SAMP(t.amount), 0) AS spend_volatility,
            COUNT(*) AS total_transactions
        FROM customers c
        JOIN transactions t USING (customer_id)
        GROUP BY
            c.customer_id, c.age, c.age_group, c.income_lakhs, c.income_band,
            c.credit_score, c.city_type, c.tenure_months, c.card_tier
        HAVING COUNT(*) >= 8
        """
    ).df()
    return df.fillna(0)


def train_segmentation(con) -> tuple[KMeans, StandardScaler, pd.DataFrame]:
    df = _build_customer_features(con)
    feature_cols = [f"avg_{category}" for category in SPEND_CATEGORIES] + [
        "txn_per_month",
        "spend_volatility",
        "income_lakhs",
        "credit_score",
        "tenure_months",
    ]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[feature_cols].to_numpy(dtype=np.float32))

    model = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(scaled)

    df["cluster_id"] = labels
    df["cluster_name"] = df["cluster_id"].map(CLUSTER_NAMES).fillna("Mixed profile")

    joblib.dump(model, MODELS_DIR / "kmeans.pkl")
    joblib.dump(scaler, MODELS_DIR / "kmeans_scaler.pkl")
    df[["customer_id", "cluster_id", "cluster_name"]].to_parquet(MODELS_DIR / "customer_segments.parquet", index=False)

    silhouette = silhouette_score(scaled, labels, sample_size=min(1000, len(df)))
    print(f"Segmentation silhouette score: {silhouette:.3f}")
    return model, scaler, df


def _build_diagnosis_training_frame(con) -> pd.DataFrame:
    frame = con.execute(
        f"""
        WITH baseline AS (
            SELECT
                customer_id,
                category,
                SUM(amount) / 4.0 AS baseline_spend_7d,
                COUNT(*) / 4.0 AS baseline_txn_7d,
                AVG(amount) AS baseline_avg_ticket
            FROM transactions
            WHERE
                timestamp >= CURRENT_TIMESTAMP - INTERVAL '35 days'
                AND timestamp < CURRENT_TIMESTAMP - INTERVAL '{RECENT_WINDOW_DAYS} days'
            GROUP BY 1, 2
        ),
        recent AS (
            SELECT
                customer_id,
                category,
                SUM(amount) AS recent_spend_7d,
                COUNT(*) AS recent_txn_7d,
                AVG(amount) AS recent_avg_ticket
            FROM transactions
            WHERE timestamp >= CURRENT_TIMESTAMP - INTERVAL '{RECENT_WINDOW_DAYS} days'
            GROUP BY 1, 2
        )
        SELECT
            c.customer_id,
            c.age,
            c.age_group,
            c.income_lakhs,
            c.income_band,
            c.credit_score,
            c.city_type,
            c.tenure_months,
            c.card_tier,
            COALESCE(b.category, r.category) AS category,
            COALESCE(b.baseline_spend_7d, 0) AS baseline_spend_7d,
            COALESCE(b.baseline_txn_7d, 0) AS baseline_txn_7d,
            COALESCE(b.baseline_avg_ticket, 0) AS baseline_avg_ticket,
            COALESCE(r.recent_spend_7d, 0) AS recent_spend_7d,
            COALESCE(r.recent_txn_7d, 0) AS recent_txn_7d,
            COALESCE(r.recent_avg_ticket, 0) AS recent_avg_ticket
        FROM customers c
        LEFT JOIN baseline b USING (customer_id)
        LEFT JOIN recent r ON c.customer_id = r.customer_id AND b.category = r.category
        WHERE COALESCE(b.category, r.category) IS NOT NULL
        """
    ).df()

    if frame.empty:
        return frame

    frame = frame.fillna(0)
    frame["spend_pct_change"] = (
        (frame["recent_spend_7d"] - frame["baseline_spend_7d"]) / frame["baseline_spend_7d"].clip(lower=1.0)
    )
    frame["txn_pct_change"] = (
        (frame["recent_txn_7d"] - frame["baseline_txn_7d"]) / frame["baseline_txn_7d"].clip(lower=1.0)
    )
    frame["ticket_pct_change"] = (
        (frame["recent_avg_ticket"] - frame["baseline_avg_ticket"]) / frame["baseline_avg_ticket"].clip(lower=1.0)
    )
    frame["severe_change"] = (
        (frame["spend_pct_change"].abs() >= 0.30)
        | (frame["txn_pct_change"].abs() >= 0.30)
        | (frame["ticket_pct_change"].abs() >= 0.25)
    ).astype(int)
    return frame


def train_diagnosis_model(con) -> tuple[XGBClassifier, dict[str, LabelEncoder], shap.TreeExplainer, list[str]]:
    df = _build_diagnosis_training_frame(con)
    if df.empty:
        raise ValueError("No transaction data found for diagnosis training.")

    encoders: dict[str, LabelEncoder] = {}
    for column in DIAGNOSIS_CATEGORICALS:
        encoder = LabelEncoder()
        df[f"{column}_enc"] = encoder.fit_transform(df[column].astype(str))
        encoders[column] = encoder

    feature_cols = [
        "age",
        "income_lakhs",
        "credit_score",
        "tenure_months",
        "baseline_spend_7d",
        "baseline_txn_7d",
        "baseline_avg_ticket",
    ] + [f"{column}_enc" for column in DIAGNOSIS_CATEGORICALS]

    X = df[feature_cols]
    y = df["severe_change"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scale_pos_weight = max((y == 0).sum() / max((y == 1).sum(), 1), 1.0)
    model = XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        verbosity=0,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="xgboost_diagnosis"):
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, probabilities)
        pr_auc = average_precision_score(y_test, probabilities)
        mlflow.log_params(
            {
                "model_type": "xgboost",
                "n_estimators": 160,
                "max_depth": 4,
                "learning_rate": 0.06,
                "training_rows": len(X_train),
                "positive_rate": float(y.mean()),
            }
        )
        mlflow.log_metrics({"roc_auc": roc_auc, "pr_auc": pr_auc})

    explainer = shap.TreeExplainer(model)
    joblib.dump(model, MODELS_DIR / "xgboost_diagnosis.pkl")
    joblib.dump(encoders, MODELS_DIR / "xgboost_encoders.pkl")
    joblib.dump(feature_cols, MODELS_DIR / "xgboost_features.pkl")
    joblib.dump(explainer, MODELS_DIR / "shap_explainer.pkl")

    return model, encoders, explainer, feature_cols


class DiagnosisEngine:
    def __init__(self) -> None:
        self.model: XGBClassifier = joblib.load(MODELS_DIR / "xgboost_diagnosis.pkl")
        self.encoders: dict[str, LabelEncoder] = joblib.load(MODELS_DIR / "xgboost_encoders.pkl")
        self.explainer: shap.TreeExplainer = joblib.load(MODELS_DIR / "shap_explainer.pkl")
        self.feature_cols: list[str] = joblib.load(MODELS_DIR / "xgboost_features.pkl")
        self.segments = pd.read_parquet(MODELS_DIR / "customer_segments.parquet")

    def _prepare_frame(self, con, alert: dict) -> pd.DataFrame:
        frame = _build_diagnosis_training_frame(con)
        frame = frame[frame["category"] == alert["category"]].copy()
        frame = frame.merge(self.segments, on="customer_id", how="left")
        frame["cluster_name"] = frame["cluster_name"].fillna("Unclustered")

        for column in DIAGNOSIS_CATEGORICALS:
            encoder = self.encoders[column]
            known = set(encoder.classes_)
            frame[f"{column}_enc"] = frame[column].astype(str).apply(lambda value: encoder.transform([value])[0] if value in known else 0)

        return frame

    def diagnose(self, con, alert: dict) -> dict:
        frame = self._prepare_frame(con, alert)
        if frame.empty:
            return {"error": "No supporting customer data found for diagnosis."}

        features = frame[self.feature_cols]
        frame["risk_probability"] = self.model.predict_proba(features)[:, 1]

        metric_name = alert["impacted_metric"]
        direction = alert["direction"]

        current_col = {
            "total_amount": "recent_spend_7d",
            "transaction_count": "recent_txn_7d",
            "avg_ticket": "recent_avg_ticket",
        }[metric_name]
        baseline_col = {
            "total_amount": "baseline_spend_7d",
            "transaction_count": "baseline_txn_7d",
            "avg_ticket": "baseline_avg_ticket",
        }[metric_name]

        if direction == "drop":
            frame["impact_value"] = (frame[baseline_col] - frame[current_col]).clip(lower=0)
            frame["direction_match"] = frame[current_col] < frame[baseline_col]
        else:
            frame["impact_value"] = (frame[current_col] - frame[baseline_col]).clip(lower=0)
            frame["direction_match"] = frame[current_col] > frame[baseline_col]

        frame["pct_change_metric"] = (
            (frame[current_col] - frame[baseline_col]) / frame[baseline_col].clip(lower=1.0)
        )

        impacted = frame[
            frame["direction_match"]
            & ((frame["impact_value"] > frame["impact_value"].median()) | (frame["risk_probability"] >= 0.55))
        ].copy()
        if impacted.empty:
            impacted = frame.nlargest(min(25, len(frame)), "risk_probability").copy()

        total_impact = max(float(impacted["impact_value"].sum()), 1.0)
        segment_breakdown = (
            impacted.groupby(SEGMENT_COLUMNS + ["cluster_name"], dropna=False)
            .agg(
                n_customers=("customer_id", "count"),
                total_impact=("impact_value", "sum"),
                avg_probability=("risk_probability", "mean"),
                baseline_value=(baseline_col, "sum"),
                current_value=(current_col, "sum"),
            )
            .reset_index()
            .sort_values(["total_impact", "avg_probability"], ascending=False)
            .head(8)
        )
        segment_breakdown["impact_share"] = segment_breakdown["total_impact"] / total_impact

        top_segment_row = segment_breakdown.iloc[0]
        top_segment = (
            f"{top_segment_row['age_group']} | {top_segment_row['income_band']} | "
            f"{top_segment_row['city_type']} | {top_segment_row['cluster_name']}"
        )

        shap_values = self.explainer.shap_values(impacted[self.feature_cols].head(min(200, len(impacted))))
        shap_array = np.asarray(shap_values)
        if shap_array.ndim == 3:
            shap_array = shap_array[:, :, 1]
        if shap_array.ndim == 1:
            shap_array = shap_array.reshape(1, -1)

        mean_shap = np.abs(shap_array).mean(axis=0)
        top_shap_features = sorted(
            zip(self.feature_cols, mean_shap),
            key=lambda item: item[1],
            reverse=True,
        )[:6]

        evidence_summary = [
            (
                f"{row.age_group} / {row.income_band} / {row.city_type} contributed "
                f"{row.impact_share:.0%} of the observed {alert['direction']} in {alert['category']}."
            )
            for row in segment_breakdown.itertuples()
        ][:3]

        return {
            "alert_id": alert["alert_id"],
            "top_segment": top_segment,
            "impacted_customers": int(len(impacted)),
            "confidence": round(float(impacted["risk_probability"].mean()), 4),
            "metric_baseline_total": round(float(impacted[baseline_col].sum()), 2),
            "metric_current_total": round(float(impacted[current_col].sum()), 2),
            "top_shap_features": [
                {"feature": feature.replace("_enc", ""), "importance": round(float(value), 4)}
                for feature, value in top_shap_features
            ],
            "segment_breakdown": segment_breakdown.to_dict("records"),
            "evidence_summary": evidence_summary,
            "top_clusters": impacted["cluster_name"].value_counts().head(3).to_dict(),
            "metric_name": metric_name,
            "direction": direction,
            "category": alert["category"],
            "avg_probability": round(float(impacted["risk_probability"].mean()), 4),
            "avg_pct_change": round(float(impacted["pct_change_metric"].mean()), 4),
        }


if __name__ == "__main__":
    import duckdb

    connection = duckdb.connect(DUCKDB_PATH)
    train_segmentation(connection)
    train_diagnosis_model(connection)
    connection.close()
