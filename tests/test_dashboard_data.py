from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd

from frontend.dashboard_data import (
    estimate_api_cost,
    fetch_paginated,
    filter_by_date,
    filter_evaluations_by_status,
    safe_error_type,
    safe_evaluation_reason,
    summarize_tokens,
)


def test_date_filter_includes_the_entire_selected_day() -> None:
    frame = pd.DataFrame(
        {
            "created_at": pd.to_datetime(
                [
                    "2026-12-10T00:00:00Z",
                    "2026-12-10T23:59:59Z",
                    "2026-12-11T00:00:00Z",
                ],
                utc=True,
            ),
        }
    )

    filtered = filter_by_date(frame, date(2026, 12, 10))

    assert len(filtered) == 2


def test_evaluation_status_filters_use_run_status_and_pass_outcome() -> None:
    frame = pd.DataFrame(
        {
            "status": ["completed", "completed", "partial", "failed"],
            "passed": [True, False, None, None],
        }
    )

    assert len(filter_evaluations_by_status(frame, "Failed")) == 1
    assert len(filter_evaluations_by_status(frame, "Partial")) == 1
    assert len(filter_evaluations_by_status(frame, "Passed")) == 1
    assert len(filter_evaluations_by_status(frame, "Did not pass")) == 1


def test_partial_token_usage_is_visible_but_cannot_be_costed_as_complete() -> None:
    frame = pd.DataFrame({"input_tokens": [120, None, -1, float("inf")]})

    token_sum, missing = summarize_tokens(
        frame,
        "input_tokens",
        source_available=True,
    )
    cost, reason = estimate_api_cost(
        token_sum,
        50,
        missing,
        0,
        "1.5",
        "2.0",
        metrics_available=True,
    )

    assert (token_sum, missing) == (120, 3)
    assert cost is None
    assert reason == "Token usage is incomplete."


def test_estimated_cost_uses_configured_rates_and_known_tokens() -> None:
    cost, reason = estimate_api_cost(
        1_000_000,
        500_000,
        0,
        0,
        "2.0",
        "4.0",
        metrics_available=True,
    )

    assert cost == 4.0
    assert reason is None


def test_non_finite_token_rates_are_not_reported_as_estimated_cost() -> None:
    cost, reason = estimate_api_cost(
        10,
        10,
        0,
        0,
        "nan",
        "2.0",
        metrics_available=True,
    )

    assert cost is None
    assert reason == "Configured token rates are invalid."


def test_error_details_and_evaluation_reasons_are_bounded_and_safe() -> None:
    assert safe_error_type("LLMRequestError") == "LLMRequestError"
    assert safe_error_type("Connection failed: password=secret") == "Redacted"
    assert safe_evaluation_reason("  reason\nwith\tspacing  ") == "reason with spacing"
    assert safe_evaluation_reason("x" * 410) == f"{'x' * 400}..."


def test_pagination_fetches_real_records_from_every_page() -> None:
    first_response = MagicMock()
    first_response.json.return_value = {
        "total": 3,
        "limit": 2,
        "offset": 0,
        "metrics": [{"id": 1}, {"id": 2}],
    }
    second_response = MagicMock()
    second_response.json.return_value = {
        "total": 3,
        "limit": 2,
        "offset": 2,
        "metrics": [{"id": 3}],
    }
    http_client = MagicMock()
    http_client.get.side_effect = [first_response, second_response]
    client_context = MagicMock()
    client_context.__enter__.return_value = http_client

    with patch(
        "frontend.dashboard_data.httpx.Client",
        return_value=client_context,
    ):
        records, error = fetch_paginated(
            "/metrics",
            "http://dashboard-test.invalid",
            limit=2,
        )

    assert records == [{"id": 1}, {"id": 2}, {"id": 3}]
    assert error is None
    assert http_client.get.call_count == 2
