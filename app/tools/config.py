import math
import os


DEFAULT_MAX_TOOL_ITERATIONS = 4
MAX_ALLOWED_TOOL_ITERATIONS = 10
DEFAULT_TAVILY_REQUEST_TIMEOUT = 10.0


class ToolConfigurationError(ValueError):
    """Raised when an AgentFlow tool setting is invalid."""


def get_max_tool_iterations() -> int:
    value = os.getenv(
        "AGENTFLOW_MAX_TOOL_ITERATIONS",
        str(DEFAULT_MAX_TOOL_ITERATIONS),
    )
    try:
        iterations = int(value)
    except ValueError as error:
        raise ToolConfigurationError(
            "AGENTFLOW_MAX_TOOL_ITERATIONS must be an integer from 0 to 10."
        ) from error

    if not 0 <= iterations <= MAX_ALLOWED_TOOL_ITERATIONS:
        raise ToolConfigurationError(
            "AGENTFLOW_MAX_TOOL_ITERATIONS must be an integer from 0 to 10."
        )
    return iterations


def get_tavily_request_timeout() -> float:
    value = os.getenv(
        "TAVILY_REQUEST_TIMEOUT",
        str(DEFAULT_TAVILY_REQUEST_TIMEOUT),
    )
    try:
        timeout = float(value)
    except ValueError as error:
        raise ToolConfigurationError(
            "TAVILY_REQUEST_TIMEOUT must be a positive number of seconds."
        ) from error

    if not math.isfinite(timeout) or timeout <= 0:
        raise ToolConfigurationError(
            "TAVILY_REQUEST_TIMEOUT must be a positive number of seconds."
        )
    return timeout
