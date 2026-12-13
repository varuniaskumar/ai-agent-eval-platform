from typing import Literal

from pydantic import BaseModel, Field, field_validator


class EvaluationRequest(BaseModel):
    input: str = Field(min_length=1, max_length=4000)
    actual_output: str = Field(min_length=1, max_length=20000)
    expected_output: str = Field(min_length=1, max_length=20000)

    @field_validator("input", "actual_output", "expected_output")
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Evaluation fields must not be blank.")
        return value


class MetricEvaluation(BaseModel):
    score: float | None = Field(default=None, ge=0, le=1)
    passed: bool | None = None
    reason: str | None = None
    threshold: float = 0.7
    error: str | None = None


class EvaluationResponse(BaseModel):
    status: Literal["completed", "partial", "failed"]
    passed: bool | None
    judge_model: str
    evaluation_latency_ms: float = Field(ge=0)
    answer_relevancy: MetricEvaluation
    answer_quality: MetricEvaluation
