import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
import math
import os
import time
from typing import Any, Literal, NamedTuple
from urllib.parse import urlparse

from app.schemas.evaluation import (
    EvaluationResponse,
    MetricEvaluation,
)


logger = logging.getLogger(__name__)

EvaluationProvider = Literal["openai", "gemini", "ollama"]
EVALUATION_THRESHOLD = 0.7
DEFAULT_EVALUATION_MODELS: dict[EvaluationProvider, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
}


class EvaluationConfigurationError(ValueError):
    """Raised when the evaluation judge cannot be configured."""


@dataclass(frozen=True)
class _EvaluationSettings:
    provider: EvaluationProvider
    model: str
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None


class _DeepEvalComponents(NamedTuple):
    answer_relevancy_metric: Callable[..., Any]
    geval_metric: Callable[..., Any]
    llm_test_case: Callable[..., Any]
    single_turn_params: Any
    openai_model: Callable[..., Any]
    gemini_model: Callable[..., Any]
    ollama_model: Callable[..., Any]


def _read_evaluation_settings() -> _EvaluationSettings:
    providers: dict[str, EvaluationProvider] = {
        "openai": "openai",
        "gemini": "gemini",
        "ollama": "ollama",
    }
    raw_provider = os.getenv(
        "AGENTFLOW_EVALUATION_PROVIDER",
        "ollama",
    ).strip().lower()
    provider = providers.get(raw_provider)
    if provider is None:
        raise EvaluationConfigurationError(
            "AGENTFLOW_EVALUATION_PROVIDER must be openai, gemini, or ollama."
        )

    default_model = (
        os.getenv("OLLAMA_MODEL", "llama3.2")
        if provider == "ollama"
        else DEFAULT_EVALUATION_MODELS[provider]
    )
    model = os.getenv("AGENTFLOW_EVALUATION_MODEL", default_model).strip()
    if not model:
        raise EvaluationConfigurationError(
            "AGENTFLOW_EVALUATION_MODEL must not be empty."
        )

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise EvaluationConfigurationError(
                "OPENAI_API_KEY must be configured for the OpenAI evaluation judge."
            )
        return _EvaluationSettings(provider, model, api_key=api_key)

    if provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise EvaluationConfigurationError(
                "GOOGLE_API_KEY must be configured for the Gemini evaluation judge."
            )
        return _EvaluationSettings(provider, model, api_key=api_key)

    base_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ).strip()
    parsed_url = urlparse(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise EvaluationConfigurationError(
            "OLLAMA_BASE_URL must be a valid HTTP or HTTPS URL."
        )
    return _EvaluationSettings(provider, model, base_url=base_url)


def _load_deepeval_components() -> _DeepEvalComponents:
    try:
        from deepeval.metrics import AnswerRelevancyMetric, GEval
        from deepeval.models import GeminiModel, OllamaModel, OpenAIModel
        from deepeval.test_case import LLMTestCase, SingleTurnParams
    except ImportError as error:
        raise EvaluationConfigurationError(
            "DeepEval and its configured model integration must be installed."
        ) from error

    return _DeepEvalComponents(
        answer_relevancy_metric=AnswerRelevancyMetric,
        geval_metric=GEval,
        llm_test_case=LLMTestCase,
        single_turn_params=SingleTurnParams,
        openai_model=OpenAIModel,
        gemini_model=GeminiModel,
        ollama_model=OllamaModel,
    )


def _create_judge(
    settings: _EvaluationSettings,
    components: _DeepEvalComponents,
) -> Any:
    if settings.provider == "openai":
        return components.openai_model(
            model=settings.model,
            api_key=settings.api_key,
        )
    if settings.provider == "gemini":
        return components.gemini_model(
            model=settings.model,
            api_key=settings.api_key,
        )
    return components.ollama_model(
        model=settings.model,
        base_url=settings.base_url,
        temperature=0,
    )


async def _measure_metric(
    metric: Any,
    test_case: Any,
    metric_name: str,
) -> MetricEvaluation:
    try:
        async_measure = getattr(metric, "a_measure", None)
        if callable(async_measure):
            await async_measure(test_case, _show_indicator=False)
        else:
            await asyncio.to_thread(
                metric.measure,
                test_case,
                _show_indicator=False,
            )

        score = metric.score
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Metric returned an invalid score.")

        return MetricEvaluation(
            score=float(score),
            passed=score >= EVALUATION_THRESHOLD,
            reason=metric.reason if isinstance(metric.reason, str) else None,
            threshold=EVALUATION_THRESHOLD,
        )
    except Exception as error:
        logger.warning(
            "DeepEval metric execution failed.",
            extra={
                "event": "deepeval_metric_failed",
                "metric": metric_name,
                "error_type": type(error).__name__,
            },
        )
        return MetricEvaluation(
            score=None,
            passed=None,
            reason=None,
            threshold=EVALUATION_THRESHOLD,
            error=f"Evaluation failed ({type(error).__name__}).",
        )


async def evaluate_answer(
    input: str,
    actual_output: str,
    expected_output: str,
) -> EvaluationResponse:
    """Evaluate one answer using independent relevance and quality metrics."""
    started_at = time.perf_counter()
    settings = _read_evaluation_settings()
    try:
        components = _load_deepeval_components()
        judge = _create_judge(settings, components)
        judge_model = judge.get_model_name()
    except EvaluationConfigurationError:
        raise
    except Exception as error:
        logger.error(
            "DeepEval judge initialization failed.",
            extra={
                "event": "deepeval_judge_initialization_failed",
                "provider": settings.provider,
                "error_type": type(error).__name__,
            },
        )
        raise EvaluationConfigurationError(
            f"Unable to initialize the {settings.provider} evaluation judge "
            f"({type(error).__name__})."
        ) from None

    test_case = components.llm_test_case(
        input=input,
        actual_output=actual_output,
        expected_output=expected_output,
    )
    params = components.single_turn_params
    answer_relevancy = components.answer_relevancy_metric(
        threshold=EVALUATION_THRESHOLD,
        model=judge,
        include_reason=True,
        async_mode=True,
    )
    answer_quality = components.geval_metric(
        name="Answer Quality",
        criteria=(
            "Assess whether the answer directly addresses the input, is "
            "factually consistent with the expected output, includes the "
            "important information, and is clear and coherent. Penalize "
            "contradictions, unsupported claims, important omissions, and "
            "irrelevant content."
        ),
        evaluation_params=[
            params.INPUT,
            params.ACTUAL_OUTPUT,
            params.EXPECTED_OUTPUT,
        ],
        threshold=EVALUATION_THRESHOLD,
        model=judge,
        include_reason=True,
        async_mode=True,
    )

    relevance_result, quality_result = await asyncio.gather(
        _measure_metric(
            answer_relevancy,
            test_case,
            "answer_relevancy",
        ),
        _measure_metric(
            answer_quality,
            test_case,
            "answer_quality",
        ),
    )

    metric_results = (relevance_result, quality_result)
    completed_metrics = [
        result for result in metric_results if result.score is not None
    ]
    if len(completed_metrics) == len(metric_results):
        status: Literal["completed", "partial", "failed"] = "completed"
        passed: bool | None = all(
            result.passed is True for result in metric_results
        )
    elif completed_metrics:
        status = "partial"
        passed = None
    else:
        status = "failed"
        passed = None

    return EvaluationResponse(
        status=status,
        passed=passed,
        judge_model=str(judge_model),
        evaluation_latency_ms=round(
            (time.perf_counter() - started_at) * 1000,
            2,
        ),
        answer_relevancy=relevance_result,
        answer_quality=quality_result,
    )
