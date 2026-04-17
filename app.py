import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import API_PORT, SPEND_CATEGORIES  # noqa: E402

API_BASE = f"http://localhost:{API_PORT}"

st.set_page_config(
    page_title="Spend Intelligence Command Center",
    page_icon="SI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero {
            background: linear-gradient(135deg, #0f4c5c, #0a9396);
            padding: 20px 24px;
            border-radius: 18px;
            color: white;
            margin-bottom: 16px;
        }
        .panel {
            border: 1px solid rgba(15, 76, 92, 0.14);
            border-radius: 16px;
            padding: 14px 16px;
            background: #f8fcfb;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(endpoint: str, params: dict | None = None):
    try:
        response = requests.get(f"{API_BASE}{endpoint}", params=params, timeout=8)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"API call failed for {endpoint}: {exc}")
        return None


def api_post(endpoint: str, payload: dict):
    try:
        response = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"API call failed for {endpoint}: {exc}")
        return None


with st.sidebar:
    st.markdown("## Spend Intelligence")
    st.caption("Real-time anomaly detection and agentic diagnosis")
    page = st.radio("Workspace", ["Executive Monitor", "Scenario Explorer", "Agent Diagnosis"])
    st.divider()

    health = api_get("/health")
    if health:
        st.success("API online")
        st.caption(f"Alerts: {health['n_alerts']} | Reports: {health['n_reports']}")
    else:
        st.warning("API offline")

    if st.button("Refresh anomaly scan", use_container_width=True):
        result = api_post("/refresh-alerts", {"limit": 80})
        if result:
            st.success(f"Generated {result['generated_alerts']} alerts")


st.markdown(
    """
    <div class="hero">
        <h2 style="margin:0;">Customer Spend Intelligence + Agentic Diagnosis</h2>
        <p style="margin:6px 0 0 0;">
            Monitor customer spend, detect multi-scenario anomalies, diagnose the root cause,
            and translate the findings into a business-ready narrative.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

alerts = api_get("/anomalies", {"limit": 50}) or []
alerts_df = pd.DataFrame(alerts)


if page == "Executive Monitor":
    st.subheader("Signal Overview")

    if alerts_df.empty:
        st.info("No anomalies available yet. Run the refresh scan from the sidebar.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open alerts", len(alerts_df))
    c2.metric("High confidence", int((alerts_df["confidence"] >= 0.75).sum()))
    c3.metric("Human review", int(alerts_df["human_review"].sum()))
    c4.metric("Distinct categories", alerts_df["category"].nunique())

    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        category = st.selectbox("Category trend", SPEND_CATEGORIES, index=0)
        trend = api_get("/spend/trend", {"category": category, "days": 90})
        if trend:
            trend_df = pd.DataFrame(trend)
            trend_df["date"] = pd.to_datetime(trend_df["date"])
            fig = px.line(
                trend_df,
                x="date",
                y="spend",
                title=f"{category.title()} spend by day",
                color_discrete_sequence=["#0a9396"],
            )
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=44, b=0))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        type_counts = alerts_df["anomaly_type"].value_counts().reset_index()
        type_counts.columns = ["anomaly_type", "count"]
        fig = px.bar(
            type_counts,
            x="count",
            y="anomaly_type",
            orientation="h",
            title="Alert mix by anomaly type",
            color="count",
            color_continuous_scale="Teal",
        )
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=44, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Alert Feed")
    feed = alerts_df.copy()
    feed["delta_pct"] = (feed["pct_delta"] * 100).round(1)
    st.dataframe(
        feed[
            [
                "alert_id",
                "category",
                "anomaly_type",
                "segment_key",
                "confidence",
                "delta_pct",
                "impacted_metric",
                "human_review",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


elif page == "Scenario Explorer":
    scenarios = api_get("/scenarios") or []
    segments = api_get("/segments") or []
    overview = api_get("/spend/overview", {"days": 30}) or []

    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("Scenario Library")
        for scenario in scenarios:
            filters = ", ".join(f"{key}={','.join(value)}" for key, value in scenario["segment_filters"].items())
            st.markdown(
                f"""
                <div class="panel">
                    <strong>{scenario['title']}</strong><br>
                    <small>{scenario['category']} | {scenario['direction']} | {scenario['impacted_metric']}</small><br>
                    <small>{scenario['business_story']}</small><br>
                    <small><b>Target filters:</b> {filters}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        st.subheader("Segment Profiles")
        if segments:
            seg_df = pd.DataFrame(segments)
            fig = px.scatter(
                seg_df,
                x="avg_income",
                y="avg_credit_score",
                size="n_customers",
                color="cluster_name",
                hover_name="cluster_name",
                title="Cluster positioning",
            )
            fig.update_layout(height=360, margin=dict(l=0, r=0, t=44, b=0))
            st.plotly_chart(fig, use_container_width=True)

    if overview:
        st.subheader("Spend Heatmap")
        overview_df = pd.DataFrame(overview)
        pivot = overview_df.pivot_table(index="age_group", columns="category", values="total_spend", aggfunc="sum", fill_value=0)
        fig = px.imshow(pivot, text_auto=".0f", color_continuous_scale="YlGnBu")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)


else:
    st.subheader("Agentic Diagnosis")
    if alerts_df.empty:
        st.info("No anomalies available yet. Run the refresh scan from the sidebar.")
        st.stop()

    options = {
        f"{row.alert_id} | {row.category} | {row.anomaly_type} | conf={row.confidence:.2f}": row.alert_id
        for row in alerts_df.itertuples()
    }
    selected_label = st.selectbox("Choose an alert", list(options.keys()))
    selected_alert_id = options[selected_label]
    selected_alert = alerts_df.loc[alerts_df["alert_id"] == selected_alert_id].iloc[0].to_dict()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence", f"{selected_alert['confidence']:.2f}")
    m2.metric("Delta vs baseline", f"{selected_alert['pct_delta'] * 100:.1f}%")
    m3.metric("Metric", selected_alert["impacted_metric"])
    m4.metric("Decision", "Human review" if selected_alert["human_review"] else "Auto path")

    if st.button("Run diagnosis pipeline", type="primary"):
        result = api_post("/trigger-analysis", {"alert_id": selected_alert_id, "force": True})
        if result:
            st.success("Pipeline triggered. Refresh this page in a few seconds.")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Structured Evidence")
        st.json(selected_alert["evidence"])
        diagnosis = api_get(f"/diagnosis/{selected_alert_id}")
        if diagnosis:
            st.markdown(f"**Top segment:** `{diagnosis['top_segment']}`")
            st.markdown(f"**Impacted customers:** {diagnosis['impacted_customers']}")
            for bullet in diagnosis.get("evidence_summary", []):
                st.write(f"- {bullet}")

            shap_df = pd.DataFrame(diagnosis.get("top_shap_features", []))
            if not shap_df.empty:
                fig = px.bar(
                    shap_df.sort_values("importance"),
                    x="importance",
                    y="feature",
                    orientation="h",
                    color="importance",
                    color_continuous_scale="Blues",
                    title="Model-backed drivers",
                )
                fig.update_layout(height=320, margin=dict(l=0, r=0, t=44, b=0))
                st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Business Narrative")
        narrative = api_get(f"/narrative/{selected_alert_id}")
        if narrative:
            st.markdown(
                f"""
                <div class="panel" style="background:#fffdf7;">
                    {narrative['narrative'].replace(chr(10), '<br><br>')}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"Generated by {narrative['model']} at {narrative['created_at'][:19]}")
        else:
            st.info("Narrative not available yet. Trigger the pipeline first.")
