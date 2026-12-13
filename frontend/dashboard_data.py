import math
import re
from datetime import date, datetime
from typing import Any

import httpx
import numpy as np
import pandas as pd
import streamlit as st


_ENDPOINT_PAGE_KEYS = {
    "/metrics": "metrics",
    "/evaluations": "evaluations",
}
_SAFE_ERROR_TYPE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,99}$")


@st.cache_data(ttl=30, show_spinner="Loading real monitoring data...")
def fetch_paginated(
    endpoint: str,
    base_url: str,
    limit: int = 500,
) -> tuple[list[dict[str, Any]], str | None]:
    page_key = _ENDPOINT_PAGE_KEYS.get(endpoint)
    if page_key is None:
        return [], "Unsupported monitoring endpoint."
    if limit < 1:
        raise ValueError("Pagination limit must be positive.")

    rows: list[dict[str, Any]] = []
    offset = 0
    try:
        with httpx.Client(timeout=15.0) as client:
            while True:
                response = client.get(
                    f"{base_url.rstrip('/')}{endpoint}",
                    params={"limit": limit, "offset": offset},
                )
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    return [], "FastAPI returned an unexpected response."

                page = payload.get(page_key)
                total = payload.get("total")
                if (
                    not isinstance(page, list)
                    or not all(isinstance(row, dict) for row in page)
                    or type(total) is not int
                    or total < 0
                ):
                    return [], "FastAPI returned an unexpected response."

                if not page:
                    if offset < total:
                        return [], "FastAPI returned incomplete paginated data."
                    break

                rows.extend(page)
                offset += len(page)
                if offset >= total:
                    break
    except httpx.HTTPStatusError as error:
        return [], f"FastAPI returned HTTP {error.response.status_code}."
    except httpx.HTTPError as error:
        return [], f"FastAPI unavailable ({type(error).__name__})."
    except (TypeError, ValueError):
        return [], "FastAPI returned an unreadable response."
    return rows, None


def to_dataframe(
    records: list[dict[str, Any]],
    datetime_fields: tuple[str, ...],
) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    for field in datetime_fields:
        if field in frame.columns:
            frame[field] = pd.to_datetime(frame[field], utc=True, errors="coerce")
    return frame


def _as_utc_timestamp(value: date | datetime) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def filter_by_date(
    frame: pd.DataFrame,
    date_range: (
        date
        | datetime
        | tuple[date | datetime | None, ...]
        | list[date | datetime | None]
        | None
    ),
) -> pd.DataFrame:
    if frame.empty or "created_at" not in frame.columns or date_range is None:
        return frame
    values = (
        (date_range,)
        if isinstance(date_range, (date, datetime))
        else tuple(date_range)
    )
    values = tuple(value for value in values if value is not None)
    if not values:
        return frame
    if len(values) not in (1, 2):
        raise ValueError("Date range must contain one or two dates.")

    start = _as_utc_timestamp(values[0])
    end = _as_utc_timestamp(values[-1])
    if end < start:
        start, end = end, start
    end += pd.Timedelta(days=1)
    return frame[(frame["created_at"] >= start) & (frame["created_at"] < end)]


def filter_evaluations_by_status(
    frame: pd.DataFrame,
    status: str,
) -> pd.DataFrame:
    if frame.empty or status == "All":
        return frame
    if status in {"Completed", "Partial", "Failed"}:
        if "status" not in frame.columns:
            return frame.iloc[0:0]
        return frame[frame["status"].astype("string") == status.lower()]
    if "passed" not in frame.columns:
        return frame.iloc[0:0]
    if status == "Passed":
        return frame[frame["passed"] == True]
    if status == "Did not pass":
        return frame[frame["passed"] == False]
    raise ValueError("Unknown evaluation status.")


def p95(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return float(numeric.quantile(0.95)) if not numeric.empty else float("nan")


def summarize_tokens(
    frame: pd.DataFrame,
    column: str,
    *,
    source_available: bool,
) -> tuple[int | None, int]:
    if not source_available:
        return None, 0
    if frame.empty:
        return 0, 0
    if column not in frame.columns:
        return None, len(frame)

    numeric = pd.to_numeric(frame[column], errors="coerce")
    valid = (
        numeric.notna()
        & np.isfinite(numeric)
        & numeric.ge(0)
        & numeric.mod(1).eq(0)
    )
    reported = numeric[valid]
    missing_count = int((~valid).sum())
    if reported.empty:
        return None, missing_count
    return int(reported.sum()), missing_count


def estimate_api_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    missing_input: int,
    missing_output: int,
    input_rate: str,
    output_rate: str,
    *,
    metrics_available: bool,
) -> tuple[float | None, str | None]:
    if not metrics_available:
        return None, "Execution metrics are unavailable."
    try:
        input_rate_value = float(input_rate)
        output_rate_value = float(output_rate)
    except (TypeError, ValueError):
        return None, "Input and output rates are not configured."
    if (
        not math.isfinite(input_rate_value)
        or not math.isfinite(output_rate_value)
        or input_rate_value < 0
        or output_rate_value < 0
    ):
        return None, "Configured token rates are invalid."
    if missing_input or missing_output or input_tokens is None or output_tokens is None:
        return None, "Token usage is incomplete."

    cost = (
        input_tokens / 1_000_000 * input_rate_value
        + output_tokens / 1_000_000 * output_rate_value
    )
    return cost, None


def safe_error_type(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        return "None"
    error_type = value.strip()
    return error_type if _SAFE_ERROR_TYPE.fullmatch(error_type) else "Redacted"


def safe_evaluation_reason(value: object, max_length: int = 400) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    reason = " ".join(value.split())
    if len(reason) > max_length:
        return f"{reason[:max_length].rstrip()}..."
    return reason
