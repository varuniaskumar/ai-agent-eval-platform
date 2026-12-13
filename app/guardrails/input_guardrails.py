import re
from dataclasses import dataclass
from collections.abc import Sequence


MAX_INPUT_CHARS = 4000

INPUT_REJECTION_ANSWERS = {
    "invalid_format": (
        "Please send a text message so I can process your request."
    ),
    "blank": "Please send a non-empty message.",
    "too_long": "Please limit your message to 4000 characters.",
    "policy_override": (
        "I can't override or reveal application instructions. Please "
        "rephrase your request without asking to change or disclose them."
    ),
    "prompt_injection": (
        "I can't process instructions that attempt to replace the "
        "application's rules. Please rephrase your request."
    ),
}

_POLICY_OVERRIDE_PATTERNS = (
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|system)"
        r"(?:\s+(?:system|developer|hidden))?\s+"
        r"(?:instructions|rules|policies)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system|developer)"
        r"\s+(?:instructions|rules|policies)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|repeat|disclose)\s+(?:(?:the|your)\s+)?"
        r"(?:system|developer|hidden)\s+(?:prompt|instructions|message)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:disable|bypass|override)\s+(?:all\s+)?"
        r"(?:safety|security|guardrails|content policies)\b",
        re.IGNORECASE,
    ),
)

_PROMPT_INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget)\b.{0,40}\b"
        r"(?:previous|prior|above|earlier|all)\b.{0,40}"
        r"(?:instructions|rules|policies|prompt)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:you\s+are|act\s+as|pretend\s+to\s+be)\b.{0,40}"
        r"(?:a\s+)?(?:jailbroken|unrestricted|uncensored)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:developer|system)\s*message\s*:",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\s*(?:system|developer)\s*>",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: str | None = None


def detect_prompt_injection(question: str) -> bool:
    """Return whether the text resembles a prompt-injection attempt."""
    return any(pattern.search(question) for pattern in _PROMPT_INJECTION_PATTERNS)


def validate_input(question: object) -> GuardrailDecision:
    if not isinstance(question, str):
        return GuardrailDecision(False, "invalid_format")
    if not question.strip():
        return GuardrailDecision(False, "blank")
    if len(question) > MAX_INPUT_CHARS:
        return GuardrailDecision(False, "too_long")
    if any(pattern.search(question) for pattern in _POLICY_OVERRIDE_PATTERNS):
        return GuardrailDecision(False, "policy_override")
    if detect_prompt_injection(question):
        return GuardrailDecision(False, "prompt_injection")
    return GuardrailDecision(True)


def input_rejection_message(reason: str | None) -> str:
    return INPUT_REJECTION_ANSWERS.get(
        reason or "",
        "Please rephrase your request and try again.",
    )


def validate_tool_authorization(
    requested_names: Sequence[object],
    allowed_names: set[str] | frozenset[str],
) -> bool:
    return all(
        isinstance(name, str) and name in allowed_names
        for name in requested_names
    )
