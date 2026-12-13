import asyncio
from contextvars import ContextVar
import logging
import math
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Literal, TypeVar
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    message_chunk_to_message,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama

load_dotenv()

LLMProvider = Literal["ollama", "openai", "gemini"]
SUPPORTED_PROVIDERS: tuple[LLMProvider, ...] = ("ollama", "openai", "gemini")
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_REQUEST_TIMEOUT = 60.0
MAX_RETRIES_LIMIT = 5

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class LLMConfigurationError(ValueError):
    """Raised when a provider's environment configuration is invalid."""


class LLMRequestError(RuntimeError):
    """Raised when a configured provider fails to generate a response."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class ModelMetadata:
    provider: LLMProvider
    model: str
    fallback_used: bool = False


_current_model_metadata: ContextVar[ModelMetadata | None] = ContextVar(
    "agentflow_model_metadata",
    default=None,
)


@dataclass(frozen=True)
class _LLMSettings:
    provider: LLMProvider
    model: str
    timeout: float
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class _RetrySettings:
    max_retries: int
    base_delay: float
    max_delay: float
    fallback_provider: LLMProvider | None
    allow_cross_provider_fallback: bool


def _required_environment_variable(name: str, provider: LLMProvider) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        raise LLMConfigurationError(
            f"{name} must be configured to use the {provider} provider."
        )
    return value.strip()


def _get_settings(provider: str | None = None) -> _LLMSettings:
    configured_provider = (
        provider if provider is not None else os.getenv("LLM_PROVIDER", "ollama")
    )
    if not isinstance(configured_provider, str):
        raise LLMConfigurationError("LLM_PROVIDER must be a supported provider name.")
    normalized_provider = configured_provider.strip().lower()
    selected_provider = next(
        (
            supported_provider
            for supported_provider in SUPPORTED_PROVIDERS
            if supported_provider == normalized_provider
        ),
        None,
    )
    if selected_provider is None:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        raise LLMConfigurationError(
            f"LLM_PROVIDER must be one of: {supported}."
        )

    raw_timeout = os.getenv(
        "LLM_REQUEST_TIMEOUT",
        str(DEFAULT_REQUEST_TIMEOUT),
    )
    try:
        timeout = float(raw_timeout)
    except ValueError as error:
        raise LLMConfigurationError(
            "LLM_REQUEST_TIMEOUT must be a positive number of seconds."
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise LLMConfigurationError(
            "LLM_REQUEST_TIMEOUT must be a positive number of seconds."
        )

    if selected_provider == "ollama":
        model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
        if not model:
            raise LLMConfigurationError("OLLAMA_MODEL must not be empty.")
        base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ).strip()
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise LLMConfigurationError(
                "OLLAMA_BASE_URL must be a valid HTTP or HTTPS URL."
            )
        return _LLMSettings(
            provider=selected_provider,
            model=model,
            timeout=timeout,
            base_url=base_url,
        )

    if selected_provider == "openai":
        return _LLMSettings(
            provider=selected_provider,
            model=_required_environment_variable("OPENAI_MODEL", selected_provider),
            timeout=timeout,
            api_key=_required_environment_variable(
                "OPENAI_API_KEY",
                selected_provider,
            ),
        )

    return _LLMSettings(
        provider=selected_provider,
        model=_required_environment_variable("GEMINI_MODEL", selected_provider),
        timeout=timeout,
        api_key=_required_environment_variable(
            "GOOGLE_API_KEY",
            selected_provider,
        ),
    )


def _create_llm(settings: _LLMSettings) -> BaseChatModel:
    if settings.provider == "ollama":
        return ChatOllama(
            model=settings.model,
            base_url=settings.base_url,
            temperature=0.2,
            client_kwargs={"timeout": settings.timeout},
            async_client_kwargs={"timeout": settings.timeout},
        )

    if settings.provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as error:
            raise LLMConfigurationError(
                "The langchain-openai integration could not be loaded."
            ) from error
        return ChatOpenAI(
            model=settings.model,
            api_key=settings.api_key,
            timeout=settings.timeout,
            max_retries=0,
            temperature=0.2,
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as error:
        raise LLMConfigurationError(
            "The langchain-google-genai integration could not be loaded."
        ) from error
    return ChatGoogleGenerativeAI(
        model=settings.model,
        api_key=settings.api_key,
        request_timeout=settings.timeout,
        # Google treats 0 as its default retry count; 1 means one total attempt.
        max_retries=1,
        temperature=0.2,
    )


def get_llm(provider: str | None = None) -> BaseChatModel:
    """Build the configured provider model using environment settings."""
    return _create_llm(_get_settings(provider))


def get_model_metadata(provider: str | None = None) -> ModelMetadata:
    settings = _get_settings(provider)
    return ModelMetadata(
        provider=settings.provider,
        model=settings.model,
    )


def get_current_model_metadata() -> ModelMetadata | None:
    """Return metadata for the last successful model call in this request."""
    return _current_model_metadata.get()


def clear_current_model_metadata() -> None:
    _current_model_metadata.set(None)


def _read_integer_setting(name: str, default: int, maximum: int) -> int:
    value = os.getenv(name, str(default))
    try:
        parsed = int(value)
    except ValueError as error:
        raise LLMConfigurationError(f"{name} must be an integer.") from error
    if not 0 <= parsed <= maximum:
        raise LLMConfigurationError(
            f"{name} must be between 0 and {maximum}."
        )
    return parsed


def _read_delay_setting(name: str, default: float) -> float:
    value = os.getenv(name, str(default))
    try:
        parsed = float(value)
    except ValueError as error:
        raise LLMConfigurationError(
            f"{name} must be a non-negative number of seconds."
        ) from error
    if not math.isfinite(parsed) or parsed < 0:
        raise LLMConfigurationError(
            f"{name} must be a non-negative number of seconds."
        )
    return parsed


def _get_retry_settings(primary_provider: LLMProvider) -> _RetrySettings:
    max_retries = _read_integer_setting(
        "LLM_MAX_RETRIES",
        default=2,
        maximum=MAX_RETRIES_LIMIT,
    )
    base_delay = _read_delay_setting("LLM_RETRY_BASE_DELAY", 0.5)
    max_delay = _read_delay_setting("LLM_RETRY_MAX_DELAY", 8.0)
    if max_delay < base_delay:
        raise LLMConfigurationError(
            "LLM_RETRY_MAX_DELAY must be greater than or equal to "
            "LLM_RETRY_BASE_DELAY."
        )

    raw_fallback = os.getenv("LLM_FALLBACK_PROVIDER", "").strip().lower()
    fallback_provider: LLMProvider | None = None
    allow_cross_provider_fallback = False
    if raw_fallback:
        fallback_provider = next(
            (
                provider
                for provider in SUPPORTED_PROVIDERS
                if provider == raw_fallback
            ),
            None,
        )
        if fallback_provider is None:
            supported = ", ".join(SUPPORTED_PROVIDERS)
            raise LLMConfigurationError(
                f"LLM_FALLBACK_PROVIDER must be one of: {supported}."
            )
        if fallback_provider == primary_provider:
            raise LLMConfigurationError(
                "LLM_FALLBACK_PROVIDER must differ from the selected provider."
            )

        raw_permission = os.getenv(
            "LLM_ALLOW_CROSS_PROVIDER_FALLBACK",
            "false",
        ).strip().lower()
        if raw_permission not in {"true", "false"}:
            raise LLMConfigurationError(
                "LLM_ALLOW_CROSS_PROVIDER_FALLBACK must be true or false."
            )
        allow_cross_provider_fallback = raw_permission == "true"

    return _RetrySettings(
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        fallback_provider=fallback_provider,
        allow_cross_provider_fallback=allow_cross_provider_fallback,
    )


def _exception_chain(error: Exception) -> list[Exception]:
    chain: list[Exception] = []
    current: Exception | None = error
    while current is not None and current not in chain and len(chain) < 6:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _http_status(error: Exception) -> int | None:
    for candidate in _exception_chain(error):
        status = getattr(candidate, "status_code", None)
        if status is None:
            status = getattr(getattr(candidate, "response", None), "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            return status
    return None


def _is_transient_error(error: Exception) -> bool:
    chain = _exception_chain(error)
    error_names = {
        type(candidate).__name__.casefold().replace("_", "")
        for candidate in chain
    }

    permanent_markers = (
        "authentication",
        "permissiondenied",
        "badrequest",
        "invalidrequest",
        "invalidargument",
        "validationerror",
        "modelnotfound",
        "notfound",
    )
    if any(
        marker in name
        for name in error_names
        for marker in permanent_markers
    ):
        return False

    status = _http_status(error)
    if status is not None:
        return status in {408, 425, 429} or status >= 500

    transient_markers = (
        "timeout",
        "connection",
        "connecterror",
        "readerror",
        "networkerror",
        "ratelimit",
        "resourceexhausted",
        "unavailable",
        "internalserver",
        "deadlineexceeded",
        "temporar",
        "overloaded",
    )
    return any(
        marker in name
        for name in error_names
        for marker in transient_markers
    )


async def invoke_with_recovery(
    provider: str | None,
    invoke: Callable[[BaseChatModel], Awaitable[_T]],
) -> _T:
    """Invoke an LLM operation with bounded retries and consented fallback."""
    primary_settings = _get_settings(provider)
    retry_settings = _get_retry_settings(primary_settings.provider)
    provider_settings = [primary_settings]
    if (
        retry_settings.fallback_provider is not None
        and retry_settings.allow_cross_provider_fallback
    ):
        provider_settings.append(
            _get_settings(retry_settings.fallback_provider)
        )

    for provider_index, settings in enumerate(provider_settings):
        is_fallback = provider_index > 0
        if is_fallback:
            logger.warning(
                "Cross-provider LLM fallback started.",
                extra={
                    "event": "llm_fallback_started",
                    "provider": primary_settings.provider,
                    "fallback_provider": settings.provider,
                },
            )

        for attempt in range(retry_settings.max_retries + 1):
            try:
                result = await invoke(_create_llm(settings))
                previous_metadata = _current_model_metadata.get()
                _current_model_metadata.set(
                    ModelMetadata(
                        provider=settings.provider,
                        model=settings.model,
                        fallback_used=(
                            is_fallback
                            or (
                                previous_metadata is not None
                                and previous_metadata.fallback_used
                            )
                        ),
                    )
                )
                return result
            except LLMConfigurationError:
                raise
            except Exception as error:
                retryable = _is_transient_error(error)
                has_retries_left = attempt < retry_settings.max_retries
                logger.warning(
                    "LLM provider request failed.",
                    extra={
                        "event": "llm_request_failed",
                        "provider": settings.provider,
                        "model": settings.model,
                        "error_type": type(error).__name__,
                        "attempt": attempt + 1,
                        "status_code": _http_status(error),
                        "reason": (
                            "retrying"
                            if retryable and has_retries_left
                            else "permanent_or_exhausted"
                        ),
                    },
                )

                if retryable and has_retries_left:
                    delay_cap = min(
                        retry_settings.max_delay,
                        retry_settings.base_delay * (2**attempt),
                    )
                    await asyncio.sleep(random.uniform(0, delay_cap))
                    continue

                if (
                    retryable
                    and not has_retries_left
                    and not is_fallback
                    and retry_settings.fallback_provider is not None
                    and not retry_settings.allow_cross_provider_fallback
                ):
                    logger.warning(
                        "LLM fallback skipped because cross-provider "
                        "permission was not granted.",
                        extra={
                            "event": "llm_fallback_skipped",
                            "provider": settings.provider,
                            "fallback_provider": retry_settings.fallback_provider,
                            "reason": "consent_not_granted",
                        },
                    )

                if (
                    retryable
                    and not has_retries_left
                    and not is_fallback
                    and len(provider_settings) > 1
                ):
                    break

                raise LLMRequestError(
                    f"The {settings.provider} model request failed.",
                    retryable=retryable,
                ) from None

    raise LLMRequestError("All configured model providers failed.")


async def generate_response(
    system_prompt: str,
    question: str,
    history: Sequence[BaseMessage] = (),
    provider: str | None = None,
) -> str:
    settings = _get_settings(provider)
    messages = [
        SystemMessage(content=system_prompt),
        *history,
        HumanMessage(content=question),
    ]
    response = await _invoke_model(settings, messages)
    if not isinstance(response.content, str):
        logger.error(
            "LLM returned non-text content.",
            extra={
                "event": "llm_invalid_response",
                "provider": settings.provider,
                "model": settings.model,
                "reason": "non_text_content",
            },
        )
        raise LLMRequestError(
            f"The {settings.provider} model returned non-text content."
        )
    return response.content


async def generate_tool_response(
    system_prompt: str,
    messages: Sequence[BaseMessage],
    tools: Sequence[BaseTool],
    provider: str | None = None,
    *,
    stream: bool = False,
    config: RunnableConfig | None = None,
) -> AIMessage:
    settings = _get_settings(provider)
    if stream:
        async def invoke_streaming(model: BaseChatModel) -> AIMessage:
            if tools:
                model = model.bind_tools(tools)

            response_chunk: AIMessageChunk | None = None
            try:
                async for chunk in model.astream(
                    [SystemMessage(content=system_prompt), *messages],
                    config=config,
                ):
                    if not isinstance(chunk, AIMessageChunk):
                        raise LLMRequestError(
                            f"The {settings.provider} model returned an invalid "
                            "streaming response."
                        )
                    response_chunk = (
                        chunk
                        if response_chunk is None
                        else response_chunk + chunk
                    )
            except Exception:
                if response_chunk is not None:
                    raise LLMRequestError(
                        f"The {settings.provider} model stream failed after "
                        "partial output."
                    ) from None
                raise

            if response_chunk is None:
                raise LLMRequestError(
                    f"The {settings.provider} model returned an empty response."
                )
            response = message_chunk_to_message(response_chunk)
            if not isinstance(response, AIMessage):
                raise LLMRequestError(
                    f"The {settings.provider} model returned an invalid response."
                )
            return response

        return await invoke_with_recovery(settings.provider, invoke_streaming)

    return await _invoke_model(
        settings,
        [SystemMessage(content=system_prompt), *messages],
        tools=tools,
        config=config,
    )


async def _invoke_model(
    settings: _LLMSettings,
    messages: Sequence[BaseMessage],
    tools: Sequence[BaseTool] | None = None,
    config: RunnableConfig | None = None,
) -> AIMessage:
    try:
        async def invoke(model: BaseChatModel) -> AIMessage:
            if tools:
                model = model.bind_tools(tools)
            return await model.ainvoke(list(messages), config=config)

        response = await invoke_with_recovery(settings.provider, invoke)
    except LLMConfigurationError:
        raise

    if not isinstance(response, AIMessage):
        logger.error(
            "LLM returned an unexpected message type.",
            extra={
                "event": "llm_invalid_response",
                "provider": settings.provider,
                "model": settings.model,
                "reason": "invalid_message_type",
            },
        )
        raise LLMRequestError(
            f"The {settings.provider} model returned an invalid response."
        )

    return response
