import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional, TypedDict

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import ANOMALY_CONFIDENCE_THRESHOLD, DUCKDB_PATH, OLLAMA_BASE_URL, OLLAMA_MODEL  # noqa: E402
from src.ml.segmentation_diagnosis import DiagnosisEngine  # noqa: E402

try:
    from langchain.prompts import PromptTemplate
    from langchain_community.llms import Ollama
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    END = "END"
    PromptTemplate = None
    Ollama = None
    StateGraph = None


class AgentState(TypedDict):
    alert: dict
    should_diagnose: bool
    human_escalation: bool
    escalation_reason: str
    diagnosis: Optional[dict]
    narrative: Optional[str]
    narrative_model: str
    pipeline_status: str
    error: Optional[str]


NARRATIVE_TEMPLATE = """
You are a senior analytics lead at a financial services company.
Write a concise plain-English narrative for business stakeholders.

Alert:
- Category: {category}
- Anomaly type: {anomaly_type}
- Segment under watch: {segment_key}
- Direction: {direction}
- Confidence: {confidence}

Diagnosis:
- Top segment: {top_segment}
- Customers impacted: {impacted_customers}
- Evidence bullets: {evidence_summary}
- Model drivers: {driver_features}

Explain:
1. What changed.
2. Why the diagnosis engine believes it changed.
3. What a business team should investigate next.

Keep it factual and under 180 words.
""".strip()


def monitor_agent(state: AgentState) -> AgentState:
    confidence = float(state["alert"].get("confidence", 0.0))
    if confidence >= ANOMALY_CONFIDENCE_THRESHOLD:
        state["should_diagnose"] = True
        state["pipeline_status"] = "diagnosing"
        return state

    state["should_diagnose"] = False
    state["human_escalation"] = True
    state["escalation_reason"] = (
        f"Confidence {confidence:.2f} is below the automation threshold "
        f"of {ANOMALY_CONFIDENCE_THRESHOLD:.2f}."
    )
    state["pipeline_status"] = "escalated"
    return state


def diagnosis_agent(state: AgentState) -> AgentState:
    try:
        engine = DiagnosisEngine()
        con = duckdb.connect(DUCKDB_PATH)
        diagnosis = engine.diagnose(con, state["alert"])
        con.close()
        if diagnosis.get("error"):
            state["error"] = diagnosis["error"]
            state["pipeline_status"] = "error"
            return state

        report_id = f"RPT_{uuid.uuid4().hex[:8].upper()}"
        diagnosis["report_id"] = report_id
        con = duckdb.connect(DUCKDB_PATH)
        con.execute(
            """
            INSERT OR REPLACE INTO diagnostic_reports
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                report_id,
                state["alert"]["alert_id"],
                datetime.utcnow(),
                diagnosis["top_segment"],
                diagnosis["impacted_customers"],
                diagnosis["confidence"],
                json.dumps(diagnosis),
            ],
        )
        con.close()

        state["diagnosis"] = diagnosis
        state["pipeline_status"] = "diagnosed"
        return state
    except Exception as exc:  # pragma: no cover - defensive runtime path
        state["error"] = str(exc)
        state["pipeline_status"] = "error"
        return state


def _fallback_narrative(alert: dict, diagnosis: dict) -> str:
    evidence = diagnosis.get("evidence_summary", [])
    driver_features = ", ".join(feature["feature"] for feature in diagnosis.get("top_shap_features", [])[:4]) or "baseline spend and customer mix"
    evidence_text = " ".join(evidence[:2]) if evidence else "The affected segment contributed the largest absolute movement versus baseline."
    return (
        f"The monitoring layer detected a {alert['anomaly_type'].replace('_', ' ')} in {alert['category']} for "
        f"{alert['segment_key']}, with confidence {alert['confidence']:.2f}. "
        f"Current {alert['impacted_metric']} moved {alert['pct_delta'] * 100:.1f}% versus baseline.\n\n"
        f"The diagnosis engine attributes the move primarily to {diagnosis.get('top_segment', 'the leading impacted segment')}. "
        f"{evidence_text} Model-backed drivers were {driver_features}.\n\n"
        f"Recommended next step: validate whether this reflects pricing, seasonality, campaign effects, or channel behaviour in the highlighted segment before acting broadly."
    )


def narrative_agent(state: AgentState) -> AgentState:
    diagnosis = state.get("diagnosis")
    if not diagnosis:
        state["error"] = "Diagnosis missing before narrative generation."
        state["pipeline_status"] = "error"
        return state

    alert = state["alert"]
    narrative = ""
    model_used = "fallback_template"

    if LANGGRAPH_AVAILABLE:
        try:
            llm = Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.2)
            prompt = PromptTemplate.from_template(NARRATIVE_TEMPLATE)
            narrative = llm.invoke(
                prompt.format(
                    category=alert["category"],
                    anomaly_type=alert["anomaly_type"],
                    segment_key=alert["segment_key"],
                    direction=alert["direction"],
                    confidence=f"{alert['confidence']:.2f}",
                    top_segment=diagnosis["top_segment"],
                    impacted_customers=diagnosis["impacted_customers"],
                    evidence_summary="; ".join(diagnosis.get("evidence_summary", [])),
                    driver_features=", ".join(feature["feature"] for feature in diagnosis.get("top_shap_features", [])[:5]),
                )
            )
            model_used = OLLAMA_MODEL
        except Exception:
            narrative = ""

    if not narrative:
        narrative = _fallback_narrative(alert, diagnosis)

    narrative_id = f"NAR_{uuid.uuid4().hex[:8].upper()}"
    con = duckdb.connect(DUCKDB_PATH)
    con.execute(
        """
        INSERT OR REPLACE INTO narrative_reports
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            narrative_id,
            alert["alert_id"],
            diagnosis["report_id"],
            datetime.utcnow(),
            narrative,
            model_used,
            len(narrative.split()),
        ],
    )
    con.close()

    state["narrative"] = narrative
    state["narrative_model"] = model_used
    state["pipeline_status"] = "complete"
    return state


def human_gate_agent(state: AgentState) -> AgentState:
    con = duckdb.connect(DUCKDB_PATH)
    con.execute(
        """
        UPDATE anomaly_alerts
        SET status = 'escalated', human_review = TRUE
        WHERE alert_id = ?
        """,
        [state["alert"]["alert_id"]],
    )
    con.close()
    state["narrative"] = f"[HUMAN REVIEW REQUIRED] {state['escalation_reason']}"
    return state


def should_diagnose_router(state: AgentState) -> Literal["diagnosis", "human_gate"]:
    return "diagnosis" if state["should_diagnose"] else "human_gate"


def after_diagnosis_router(state: AgentState):
    return END if state.get("error") else "narrative"


def build_agent_graph():
    if not LANGGRAPH_AVAILABLE:
        return None
    graph = StateGraph(AgentState)
    graph.add_node("monitor_node", monitor_agent)
    graph.add_node("diagnosis_node", diagnosis_agent)
    graph.add_node("narrative_node", narrative_agent)
    graph.add_node("human_gate_node", human_gate_agent)
    graph.set_entry_point("monitor_node")
    graph.add_conditional_edges("monitor_node", should_diagnose_router, {"diagnosis": "diagnosis_node", "human_gate": "human_gate_node"})
    graph.add_conditional_edges("diagnosis_node", after_diagnosis_router, {"narrative": "narrative_node", END: END})
    graph.add_edge("narrative_node", END)
    graph.add_edge("human_gate_node", END)
    return graph.compile()


class AgentPipeline:
    def __init__(self) -> None:
        self.graph = build_agent_graph()

    def run(self, alert: dict) -> dict:
        state: AgentState = {
            "alert": alert,
            "should_diagnose": False,
            "human_escalation": False,
            "escalation_reason": "",
            "diagnosis": None,
            "narrative": None,
            "narrative_model": "",
            "pipeline_status": "running",
            "error": None,
        }
        if self.graph is not None:
            return self.graph.invoke(state)

        state = monitor_agent(state)
        if state["should_diagnose"]:
            state = diagnosis_agent(state)
            if not state.get("error"):
                state = narrative_agent(state)
        else:
            state = human_gate_agent(state)
        return state


if __name__ == "__main__":
    sample_alert = {
        "alert_id": "ALT_SAMPLE",
        "category": "travel",
        "anomaly_type": "spend_drop",
        "impacted_metric": "total_amount",
        "direction": "drop",
        "segment_key": "gen_z | low | metro",
        "confidence": 0.84,
        "pct_delta": -0.44,
    }
    print(AgentPipeline().run(sample_alert))
