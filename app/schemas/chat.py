from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(
        min_length=1,
        max_length=100
    )
    message: str = Field(
        min_length=1,
        max_length=4000
    )
    provider: Literal["ollama", "openai", "gemini"] | None = None


class ChatStreamRequest(ChatRequest):
    buffered: bool = False


class ChatResponse(BaseModel):
    agent: str
    answer: str
    latency_ms: float
    provider: str | None
    model: str | None
    fallback_used: bool = False