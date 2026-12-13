import json
import logging
from datetime import datetime, timezone


_SAFE_FIELDS = (
    "event",
    "provider",
    "fallback_provider",
    "model",
    "metric",
    "error_type",
    "attempt",
    "status_code",
    "retryable",
    "agent",
    "reason",
)


class _SafeJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": "application_event",
        }
        for field in _SAFE_FIELDS:
            value = getattr(record, field, None)
            if isinstance(value, str) and len(value) <= 100:
                payload[field] = value
            elif isinstance(value, (int, float, bool)):
                payload[field] = value
        return json.dumps(payload, separators=(",", ":"))


def configure_logging() -> None:
    """Emit only allowlisted structured fields for application log records."""
    app_logger = logging.getLogger("app")
    if getattr(app_logger, "_agentflow_logging_configured", False):
        return

    handler = logging.StreamHandler()
    handler.setFormatter(_SafeJsonFormatter())
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    app_logger._agentflow_logging_configured = True
