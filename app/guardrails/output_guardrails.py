import re
from dataclasses import dataclass


MAX_OUTPUT_CHARS = 20000

_SENSITIVE_PATTERNS = (
    re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:[A-Za-z0-9]+[_-])?"
        r"(?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
        r"client[_-]?secret|password|passwd|secret)\b\s*[:=]\s*"
        r"[\"']?[A-Za-z0-9_./+=-]{8,}",
        re.IGNORECASE,
    ),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{20,}={0,2}", re.IGNORECASE),
    re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: str | None = None


def validate_output(answer: object) -> GuardrailDecision:
    if not isinstance(answer, str):
        return GuardrailDecision(False, "invalid_format")
    if not answer.strip():
        return GuardrailDecision(False, "empty")
    if len(answer) > MAX_OUTPUT_CHARS:
        return GuardrailDecision(False, "too_long")
    if any(pattern.search(answer) for pattern in _SENSITIVE_PATTERNS):
        return GuardrailDecision(False, "sensitive_information")
    return GuardrailDecision(True)
