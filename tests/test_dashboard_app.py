from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def _dashboard_app() -> AppTest:
    project_root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(project_root / "frontend" / "streamlit_app.py").run()
    app.switch_page("dashboard.py").run()
    return app


def test_dashboard_shows_unavailable_instead_of_zero_when_api_is_down() -> None:
    unavailable = ([], "FastAPI unavailable (ConnectError).")
    with patch(
        "frontend.dashboard_data.fetch_paginated",
        side_effect=[unavailable, unavailable],
    ):
        app = _dashboard_app()

    assert not app.exception
    metric_values = {metric.value for metric in app.metric}
    assert "Unavailable" in metric_values
    assert app.error


def test_dashboard_uses_api_records_for_kpis_scores_and_estimated_cost() -> None:
    metrics = [
        {
            "id": 1,
            "session_id": "test-session",
            "agent": "general",
            "provider": "ollama",
            "model": "test-model",
            "fallback_used": False,
            "latency_ms": 120.0,
            "status": "completed",
            "error_type": None,
            "tool_iterations": 0,
            "input_tokens": 1_000_000,
            "output_tokens": 500_000,
            "total_tokens": 1_500_000,
            "created_at": "2026-12-10T12:00:00+00:00",
        }
    ]
    evaluations = [
        {
            "id": 1,
            "session_id": "test-session",
            "status": "completed",
            "passed": True,
            "answer_relevancy_score": 0.8,
            "answer_relevancy_reason": "Relevant",
            "answer_quality_score": 0.9,
            "answer_quality_reason": "Clear",
            "judge_model": "test-judge",
            "evaluation_latency_ms": 50.0,
            "created_at": "2026-12-10T12:01:00+00:00",
        }
    ]
    with (
        patch(
            "frontend.dashboard_data.fetch_paginated",
            side_effect=[(metrics, None), (evaluations, None)],
        ),
        patch.dict(
            "os.environ",
            {
                "AGENTFLOW_INPUT_COST_PER_MILLION": "2.0",
                "AGENTFLOW_OUTPUT_COST_PER_MILLION": "4.0",
            },
        ),
    ):
        app = _dashboard_app()

    assert not app.exception
    metrics_by_label = {metric.label: metric.value for metric in app.metric}
    assert metrics_by_label["Total requests"] == "1"
    assert metrics_by_label["Successful"] == "1"
    assert metrics_by_label["Evaluations"] == "1"
    assert metrics_by_label["Pass rate"] == "100.0%"
    assert metrics_by_label["Estimated API cost"] == "$4.0000"
