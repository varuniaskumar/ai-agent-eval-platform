import os
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from frontend.dashboard_data import (
    estimate_api_cost,
    fetch_paginated,
    filter_by_date,
    filter_evaluations_by_status,
    p95,
    safe_error_type,
    safe_evaluation_reason,
    summarize_tokens,
    to_dataframe,
)

load_dotenv()

API_URL = os.getenv("AGENTFLOW_API_URL", "http://127.0.0.1:8000").rstrip("/")


def echarts_bar(labels: list[str], values: list[float], alt: str) -> None:
    frame = pd.DataFrame({"category": labels, "count": values})
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": frame},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
            "yAxis": {"type": "value"},
            "series": [{"type": "bar", "encode": {"x": "category", "y": "count"}}],
        },
        height=300,
        alt=alt,
    )


st.caption("Live operational metrics sourced from AgentFlow FastAPI and MySQL")

metrics_rows, metrics_error = fetch_paginated("/metrics", API_URL)
evaluations_rows, evaluations_error = fetch_paginated("/evaluations", API_URL)

metrics = to_dataframe(metrics_rows, ("created_at",))
evaluations = to_dataframe(evaluations_rows, ("created_at",))

if metrics_error:
    st.error(metrics_error)
if evaluations_error:
    st.error(evaluations_error)

earliest_dates = [
    frame["created_at"].dropna().min().date()
    for frame in (metrics, evaluations)
    if not frame.empty and "created_at" in frame.columns and frame["created_at"].notna().any()
]
earliest_date = min(earliest_dates) if earliest_dates else (
    datetime.now(timezone.utc).date() - timedelta(days=30)
)

default_end = datetime.now(timezone.utc).date()
with st.container(horizontal=True, vertical_alignment="bottom"):
    date_range = st.date_input(
        "Date range",
        value=(earliest_date, default_end),
        key="dashboard_date_range",
    )
    agent_options = ["All"] + sorted(
        str(value) for value in metrics["agent"].dropna().unique()
    ) if not metrics.empty and "agent" in metrics.columns else ["All"]
    agent = st.segmented_control(
        "Agent",
        agent_options,
        default="All",
        selection_mode="single",
        key="dashboard_agent",
    )
    model_options = ["All"] + sorted(
        str(value) for value in metrics["model"].dropna().unique()
    ) if not metrics.empty and "model" in metrics.columns else ["All"]
    model = st.selectbox("Model", model_options, key="dashboard_model")

evaluation_status = st.segmented_control(
    "Evaluation status",
    ["All", "Completed", "Partial", "Failed", "Passed", "Did not pass"],
    default="All",
    key="dashboard_evaluation_status",
)

filtered_metrics = filter_by_date(metrics, date_range)
filtered_evaluations = filter_by_date(evaluations, date_range)

if agent and agent != "All" and "agent" in filtered_metrics.columns:
    filtered_metrics = filtered_metrics[
        filtered_metrics["agent"].astype("string") == str(agent)
    ]
if model != "All" and "model" in filtered_metrics.columns:
    filtered_metrics = filtered_metrics[
        filtered_metrics["model"].astype("string") == str(model)
    ]

filtered_evaluations = filter_evaluations_by_status(
    filtered_evaluations,
    evaluation_status or "All",
)

if (agent and agent != "All") or model != "All":
    if "session_id" in filtered_evaluations.columns:
        matching_sessions = set(
            filtered_metrics["session_id"].dropna().astype(str)
        ) if "session_id" in filtered_metrics.columns else set()
        linked_evaluations = filtered_evaluations["session_id"].notna()
        filtered_evaluations = filtered_evaluations[
            ~linked_evaluations
            | filtered_evaluations["session_id"].astype("string").isin(matching_sessions)
        ]

st.caption(
    "Date range applies to both datasets. Agent and model filters narrow execution "
    "metrics and linked evaluations; unlinked evaluations remain included. "
    "Evaluation status filters only evaluation records."
)

metrics_available = metrics_error is None
total_requests = len(filtered_metrics) if metrics_available else None
if metrics_available and filtered_metrics.empty:
    successful = 0
    failed = 0
elif metrics_available and "status" in filtered_metrics.columns:
    statuses = filtered_metrics["status"].astype("string")
    successful: int | None = int((statuses == "completed").sum())
    failed: int | None = int(
        statuses.isin(["failed", "incomplete", "rejected"]).sum()
    )
else:
    successful = None
    failed = None

if metrics_available and "latency_ms" in filtered_metrics.columns:
    latency_values = pd.to_numeric(
        filtered_metrics["latency_ms"],
        errors="coerce",
    ).dropna()
    average_latency = (
        float(latency_values.mean()) if not latency_values.empty else float("nan")
    )
    latency_p95 = p95(latency_values)
else:
    average_latency = float("nan")
    latency_p95 = float("nan")

with st.container(horizontal=True):
    st.metric(
        "Total requests",
        "Unavailable" if total_requests is None else f"{total_requests:,}",
        border=True,
    )
    st.metric(
        "Successful",
        "Unavailable" if successful is None else f"{successful:,}",
        border=True,
    )
    st.metric(
        "Failed / rejected",
        "Unavailable" if failed is None else f"{failed:,}",
        help="Includes failed executions and requests rejected by input guardrails.",
        border=True,
    )
    st.metric(
        "Average latency",
        "Unavailable" if pd.isna(average_latency) else f"{average_latency:,.1f} ms",
        border=True,
    )
    st.metric(
        "P95 latency",
        "Unavailable" if pd.isna(latency_p95) else f"{latency_p95:,.1f} ms",
        border=True,
    )

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Request distribution")
        if metrics_error:
            st.info("Request distribution is unavailable while FastAPI cannot be reached.")
        elif filtered_metrics.empty:
            st.info("No execution metrics are available for the selected filters.")
        elif "agent" not in filtered_metrics.columns:
            st.info("Agent distribution is unavailable in the returned metric records.")
        else:
            counts = (
                filtered_metrics["agent"]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
            )
            echarts_bar(
                counts.index.tolist(),
                counts.astype(float).tolist(),
                "Execution request count by agent",
            )

with right:
    with st.container(border=True):
        st.subheader("Model usage")
        if metrics_error:
            st.info("Model usage is unavailable while FastAPI cannot be reached.")
        elif filtered_metrics.empty:
            st.info("No model usage is available for the selected filters.")
        elif "model" not in filtered_metrics.columns:
            st.info("Model usage is unavailable in the returned metric records.")
        else:
            counts = (
                filtered_metrics["model"]
                .fillna("Unavailable")
                .astype(str)
                .value_counts()
            )
            echarts_bar(
                counts.index.tolist(),
                counts.astype(float).tolist(),
                "Execution request count by model",
            )

with st.container(border=True):
    st.subheader("Latency trend")
    if metrics_error:
        st.info("Latency history is unavailable while FastAPI cannot be reached.")
    elif filtered_metrics.empty or "latency_ms" not in filtered_metrics:
        st.info("No latency samples are available.")
    else:
        trend = filtered_metrics.copy()
        trend["latency_ms"] = pd.to_numeric(trend["latency_ms"], errors="coerce")
        trend = (
            trend.dropna(subset=["created_at", "latency_ms"])
            .set_index("created_at")
            .resample("1h")["latency_ms"]
            .mean()
            .reset_index()
            .rename(columns={"created_at": "time", "latency_ms": "average_latency_ms"})
        )
        if trend.empty:
            st.info("No latency samples are available.")
        else:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "ms"},
                    "dataset": {"source": trend},
                    "xAxis": {"type": "time"},
                    "yAxis": {"type": "value"},
                    "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                    "series": [{"type": "line", "showSymbol": False, "encode": {"x": "time", "y": "average_latency_ms"}}],
                },
                height=320,
                alt="Average execution latency trend over time",
            )

evaluations_available = evaluations_error is None
evaluation_total = len(filtered_evaluations) if evaluations_available else None
if not evaluations_available:
    completed_eval: int | None = None
    evaluation_pass_rate: float | None = None
elif filtered_evaluations.empty:
    completed_eval = 0
    evaluation_pass_rate = None
elif {"status", "passed"}.issubset(filtered_evaluations.columns):
    completed_rows = filtered_evaluations[
        (filtered_evaluations["status"].astype("string") == "completed")
        & filtered_evaluations["passed"].notna()
    ]
    completed_eval = len(completed_rows)
    evaluation_pass_rate = (
        float((completed_rows["passed"] == True).sum() / completed_eval * 100)
        if completed_eval
        else None
    )
else:
    completed_eval = None
    evaluation_pass_rate = None

relevance_scores = (
    pd.to_numeric(filtered_evaluations["answer_relevancy_score"], errors="coerce").dropna()
    if evaluations_available and "answer_relevancy_score" in filtered_evaluations
    else pd.Series(dtype=float)
)
quality_scores = (
    pd.to_numeric(filtered_evaluations["answer_quality_score"], errors="coerce").dropna()
    if evaluations_available and "answer_quality_score" in filtered_evaluations
    else pd.Series(dtype=float)
)

with st.container(horizontal=True):
    st.metric(
        "Evaluations",
        "Unavailable" if evaluation_total is None else f"{evaluation_total:,}",
        border=True,
    )
    st.metric(
        "Relevance score",
        "Unavailable" if relevance_scores.empty else f"{relevance_scores.mean():.2f}",
        border=True,
    )
    st.metric(
        "Answer quality",
        "Unavailable" if quality_scores.empty else f"{quality_scores.mean():.2f}",
        border=True,
    )
    st.metric(
        "Pass rate",
        "Unavailable" if evaluation_pass_rate is None else f"{evaluation_pass_rate:.1f}%",
        help=(
            "Passed completed evaluations divided by completed evaluations with a "
            "pass result. Partial and failed runs are excluded."
        ),
        border=True,
    )

with st.container(border=True):
    st.subheader("Evaluation trend")
    if evaluations_error:
        st.info("Evaluation trends are unavailable while FastAPI cannot be reached.")
    elif filtered_evaluations.empty or "created_at" not in filtered_evaluations.columns:
        st.info("No evaluation records are available for the selected filters.")
    else:
        eval_trend = filtered_evaluations.copy()
        for column in ("answer_relevancy_score", "answer_quality_score"):
            if column not in eval_trend:
                eval_trend[column] = None
        eval_trend["answer_relevancy_score"] = pd.to_numeric(
            eval_trend["answer_relevancy_score"], errors="coerce"
        )
        eval_trend["answer_quality_score"] = pd.to_numeric(
            eval_trend["answer_quality_score"], errors="coerce"
        )
        eval_trend = (
            eval_trend.dropna(subset=["created_at"])
            .set_index("created_at")
            .resample("1D")[["answer_relevancy_score", "answer_quality_score"]]
            .mean()
            .reset_index()
            .rename(columns={"created_at": "date"})
        )
        if eval_trend.empty:
            st.info("No dated evaluation scores are available.")
        else:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": eval_trend},
                    "xAxis": {"type": "time"},
                    "yAxis": {"type": "value", "min": 0, "max": 1},
                    "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                    "series": [
                        {"type": "line", "name": "Relevance", "showSymbol": False,
                         "encode": {"x": "date", "y": "answer_relevancy_score"}},
                        {"type": "line", "name": "Answer quality", "showSymbol": False,
                         "encode": {"x": "date", "y": "answer_quality_score"}},
                    ],
                },
                height=320,
                alt="Daily average answer relevancy and quality evaluation scores",
            )

input_tokens, missing_input_tokens = summarize_tokens(
    filtered_metrics,
    "input_tokens",
    source_available=metrics_available,
)
output_tokens, missing_output_tokens = summarize_tokens(
    filtered_metrics,
    "output_tokens",
    source_available=metrics_available,
)
total_tokens, missing_total_tokens = summarize_tokens(
    filtered_metrics,
    "total_tokens",
    source_available=metrics_available,
)

input_cost = os.getenv("AGENTFLOW_INPUT_COST_PER_MILLION", "").strip()
output_cost = os.getenv("AGENTFLOW_OUTPUT_COST_PER_MILLION", "").strip()
estimated_cost, cost_unavailable_reason = estimate_api_cost(
    input_tokens,
    output_tokens,
    missing_input_tokens,
    missing_output_tokens,
    input_cost,
    output_cost,
    metrics_available=metrics_available,
)


def _format_token_total(value: int | None, missing: int) -> str:
    if value is None:
        return "Unavailable"
    suffix = "*" if missing else ""
    return f"{value:,}{suffix}"

with st.container(horizontal=True):
    st.metric(
        "Input tokens",
        _format_token_total(input_tokens, missing_input_tokens)
        if metrics_available
        else "Unavailable",
        border=True,
    )
    st.metric(
        "Output tokens",
        _format_token_total(output_tokens, missing_output_tokens)
        if metrics_available
        else "Unavailable",
        border=True,
    )
    st.metric(
        "Total tokens",
        _format_token_total(total_tokens, missing_total_tokens)
        if metrics_available
        else "Unavailable",
        border=True,
    )
    st.metric(
        "Estimated API cost",
        "Unavailable" if estimated_cost is None else f"${estimated_cost:.4f}",
        help=(
            cost_unavailable_reason
            if estimated_cost is None
            else "Estimate from configured USD-per-million input and output token rates."
        ),
        border=True,
    )
st.caption(
    "* Token totals include only records with reported usage. Estimated cost is "
    "unavailable unless both input and output token counts are complete."
)

with st.container(border=True):
    st.subheader("Recent execution history")
    if metrics_error:
        st.info("Execution history is unavailable while FastAPI cannot be reached.")
    elif filtered_metrics.empty:
        st.info("No execution history is available for the selected filters.")
    elif "created_at" not in filtered_metrics.columns:
        st.info("Execution history is missing timestamps.")
    else:
        history = filtered_metrics.sort_values(
            "created_at",
            ascending=False,
            na_position="last",
        ).head(100).copy()
        for field in ("session_id", "error_type"):
            if field not in history.columns:
                history[field] = pd.NA
        history["created_at"] = history["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
        evaluation_by_session: dict[str, dict[str, Any]] = {}
        if (
            evaluations_available
            and not filtered_evaluations.empty
            and "session_id" in filtered_evaluations.columns
            and "created_at" in filtered_evaluations.columns
        ):
            for _, row in filtered_evaluations.sort_values(
                "created_at",
                ascending=False,
                na_position="last",
            ).iterrows():
                session_id = row.get("session_id")
                if (
                    isinstance(session_id, str)
                    and session_id
                    and session_id not in evaluation_by_session
                ):
                    evaluation_by_session[session_id] = row.to_dict()

        def _evaluation_reason(session_id: object) -> str:
            if not evaluations_available:
                return "Unavailable"
            if not isinstance(session_id, str) or session_id not in evaluation_by_session:
                return "Not evaluated"
            evaluation = evaluation_by_session[session_id]
            reasons = [
                reason
                for reason in (
                    safe_evaluation_reason(evaluation.get("answer_relevancy_reason")),
                    safe_evaluation_reason(evaluation.get("answer_quality_reason")),
                )
                if reason
            ]
            return " | ".join(reasons) if reasons else "No reason recorded"

        history["evaluation_reasons"] = history["session_id"].map(_evaluation_reason)
        history["error_details"] = history["error_type"].map(safe_error_type)
        display_columns = [
            "created_at",
            "session_id",
            "agent",
            "provider",
            "model",
            "status",
            "latency_ms",
            "total_tokens",
            "fallback_used",
            "tool_iterations",
            "evaluation_reasons",
            "error_details",
        ]
        history = history[[column for column in display_columns if column in history]]
        st.dataframe(
            history,
            hide_index=True,
            height=420,
            alt="Recent AgentFlow executions with status, latency, usage, evaluation reasons, and safe error details",
            column_config={
                "latency_ms": st.column_config.NumberColumn(
                    "Latency",
                    format="%.1f ms",
                ),
                "total_tokens": st.column_config.NumberColumn(
                    "Total tokens",
                    format="localized",
                ),
                "evaluation_reasons": st.column_config.TextColumn(
                    "Evaluation reasons",
                ),
                "error_details": st.column_config.TextColumn(
                    "Safe error detail",
                ),
            },
        )
