from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import asyncio
import json
import time
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi import Query
from langchain_core.messages import AIMessageChunk, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from starlette.responses import StreamingResponse

from app.schemas.chat import ChatRequest, ChatResponse, ChatStreamRequest
from app.schemas.evaluation import EvaluationRequest, EvaluationResponse
from app.evaluation.deepeval_service import (
    EvaluationConfigurationError,
    evaluate_answer,
)
from app.guardrails.input_guardrails import (
    input_rejection_message,
    validate_input,
)
from app.guardrails.output_guardrails import validate_output
from app.database.repository import (
    DatabaseOperationError,
    get_session_history,
    retrieve_conversation,
    retrieve_evaluations,
    retrieve_metrics,
    store_assistant_response,
    store_evaluation_result,
    store_execution_metric,
    store_user_message,
)
from app.database.connection import close_database
from app.services.conversation_memory import _get_max_history_turns
from app.services.llm_service import (
    LLMConfigurationError,
    LLMRequestError,
    ModelMetadata,
    SUPPORTED_PROVIDERS,
    clear_current_model_metadata,
    get_current_model_metadata,
    get_model_metadata,
)
from app.services.logging_config import configure_logging
from app.services.mcp_client_service import (
    MCPToolServiceError,
    mcp_client_service,
)
from app.tools.config import (
    ToolConfigurationError,
    get_max_tool_iterations,
    get_tavily_request_timeout,
)
from app.workflows.graph import OUTPUT_REJECTION_ANSWER, agent_graph

configure_logging()

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    await mcp_client_service.connect()
    try:
        yield
    finally:
        await mcp_client_service.close()
        await close_database()


app = FastAPI(title="AgentFlow AI", lifespan=lifespan)

logger = logging.getLogger(__name__)


def _sse_event(event: str, data: dict[str, object]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def _visible_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        block
        if isinstance(block, str)
        else block["text"]
        for block in content
        if isinstance(block, str)
        or (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    )


def _safe_stream_error(error: Exception) -> tuple[str, str]:
    if isinstance(error, MCPToolServiceError):
        return "mcp_unavailable", "A required tool service is unavailable."
    if isinstance(error, ToolConfigurationError):
        return "tool_configuration_error", "Agent tools are not configured."
    if isinstance(error, LLMConfigurationError):
        return "llm_configuration_error", "The selected model is not configured."
    if isinstance(error, TimeoutError):
        return "stream_timeout", "The response timed out before it completed."
    if isinstance(error, LLMRequestError):
        return "model_request_failed", "The model could not complete this request."
    return "agent_execution_failed", "Unable to complete this response."


def _result_model_metadata(
    result: dict[str, object],
    provider: str | None,
    *,
    allow_configured_fallback: bool = True,
) -> ModelMetadata | None:
    result_provider = next(
        (
            supported
            for supported in SUPPORTED_PROVIDERS
            if supported == result.get("model_provider")
        ),
        None,
    )
    result_model = result.get("model_name")
    if result_provider is not None and isinstance(result_model, str):
        return ModelMetadata(
            provider=result_provider,
            model=result_model,
            fallback_used=result.get("fallback_used") is True,
        )

    current_metadata = get_current_model_metadata()
    if current_metadata is not None:
        return current_metadata
    if allow_configured_fallback and result.get("agent") != "guardrail":
        return get_model_metadata(provider)
    return None


async def _persist_stream_metric(
    request: ChatStreamRequest,
    *,
    agent: str,
    status: str,
    latency_ms: float,
    model_metadata: object | None = None,
    tool_iterations: int = 0,
    error_type: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    try:
        await store_execution_metric(
            session_id=request.session_id,
            agent=agent,
            provider=getattr(model_metadata, "provider", request.provider),
            model=getattr(model_metadata, "model", None),
            fallback_used=bool(
                getattr(model_metadata, "fallback_used", False)
            ),
            latency_ms=latency_ms,
            status=status,
            tool_iterations=tool_iterations,
            error_type=error_type,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
    except DatabaseOperationError:
        logger.error(
            "Database stream metric persistence failed.",
            extra={"event": "database_persistence_failed"},
        )


async def _get_resume_history(
    session_id: str,
    config: RunnableConfig,
    max_messages: int,
) -> list[AnyMessage]:
    checkpoint = await agent_graph.aget_state(config)
    if checkpoint.values.get("messages"):
        return []
    return await get_session_history(session_id, max_messages=max_messages)


async def _persist_failed_execution(
    request: ChatRequest,
    error_type: str,
    latency_ms: float,
) -> None:
    try:
        await store_execution_metric(
            session_id=request.session_id,
            agent="unknown",
            provider=request.provider,
            model=None,
            fallback_used=False,
            latency_ms=latency_ms,
            status="failed",
            tool_iterations=0,
            error_type=error_type,
        )
    except DatabaseOperationError:
        logger.error(
            "Database failure metric persistence failed.",
            extra={"event": "database_persistence_failed"},
        )


@app.get("/")
async def root():
    return {"message": "Welcome to AgentFlow AI"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    start_time = time.perf_counter()
    clear_current_model_metadata()

    try:
        input_decision = validate_input(request.message)
        if not input_decision.allowed:
            logger.warning(
                "Input rejected before graph execution.",
                extra={
                    "event": "input_guardrail_rejected",
                    "agent": "guardrail",
                    "reason": input_decision.reason or "invalid_input",
                },
            )
            try:
                await store_execution_metric(
                    session_id=request.session_id,
                    agent="guardrail",
                    provider=request.provider,
                    model=None,
                    fallback_used=False,
                    latency_ms=(time.perf_counter() - start_time) * 1000,
                    status="rejected",
                    tool_iterations=0,
                    error_type=input_decision.reason,
                )
            except DatabaseOperationError:
                logger.error(
                    "Database rejection metric persistence failed.",
                    extra={"event": "database_persistence_failed"},
                )
            return ChatResponse(
                agent="guardrail",
                answer=input_rejection_message(input_decision.reason),
                latency_ms=round(
                    (time.perf_counter() - start_time) * 1000,
                    2,
                ),
                provider=None,
                model=None,
                fallback_used=False,
            )

        max_tool_iterations = get_max_tool_iterations()
        get_tavily_request_timeout()
        graph_config: RunnableConfig = {
            "configurable": {
                "thread_id": request.session_id,
            },
            "recursion_limit": max_tool_iterations * 2 + 10,
        }
        history: list[object] = []
        try:
            history = await _get_resume_history(
                request.session_id,
                graph_config,
                max_messages=_get_max_history_turns() * 2,
            )
            await store_user_message(request.session_id, request.message)
        except DatabaseOperationError:
            logger.error(
                "Database conversation operation failed.",
                extra={"event": "database_operation_failed"},
            )
        result = await agent_graph.ainvoke({
            "session_id": request.session_id,
            "question": request.message,
            "provider": request.provider,
            "model_provider": None,
            "model_name": None,
            "fallback_used": False,
            "messages": [
                *history,
                HumanMessage(content=request.message),
            ],
            "tool_iterations": 0,
        }, config=graph_config)

        latency = (
            time.perf_counter() - start_time
        ) * 1000
        model_metadata = _result_model_metadata(result, request.provider)

        response = ChatResponse(
            agent=result["agent"],
            answer=result["answer"],
            latency_ms=round(latency, 2),
            provider=model_metadata.provider if model_metadata else None,
            model=model_metadata.model if model_metadata else None,
            fallback_used=(
                model_metadata.fallback_used
                if model_metadata
                else False
            ),
        )
        try:
            await store_assistant_response(
                request.session_id,
                response.answer,
            )
            await store_execution_metric(
                session_id=request.session_id,
                agent=response.agent,
                provider=response.provider,
                model=response.model,
                fallback_used=response.fallback_used,
                latency_ms=response.latency_ms,
                status="completed",
                tool_iterations=result.get("tool_iterations", 0),
                input_tokens=result.get("input_tokens"),
                output_tokens=result.get("output_tokens"),
                total_tokens=result.get("total_tokens"),
            )
        except DatabaseOperationError:
            logger.error(
                "Database result persistence failed.",
                extra={"event": "database_persistence_failed"},
            )
        return response

    except MCPToolServiceError as error:
        logger.error(
            "MCP client service is unavailable.",
            extra={"event": "mcp_client_unavailable"},
        )
        await _persist_failed_execution(
            request,
            "MCPToolServiceError",
            (time.perf_counter() - start_time) * 1000,
        )
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from None

    except ToolConfigurationError as error:
        logger.error(
            "Tool configuration is invalid.",
            extra={"event": "tool_configuration_invalid"},
        )
        await _persist_failed_execution(
            request,
            "ToolConfigurationError",
            (time.perf_counter() - start_time) * 1000,
        )
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from None

    except LLMConfigurationError as error:
        logger.error(
            "LLM configuration is invalid.",
            extra={"event": "llm_configuration_invalid"},
        )
        await _persist_failed_execution(
            request,
            "LLMConfigurationError",
            (time.perf_counter() - start_time) * 1000,
        )
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from None

    except LLMRequestError as error:
        logger.error(
            "LLM request failed.",
            extra={
                "event": "llm_request_failed",
                "retryable": error.retryable,
            },
        )
        await _persist_failed_execution(
            request,
            "LLMRequestError",
            (time.perf_counter() - start_time) * 1000,
        )
        raise HTTPException(
            status_code=502,
            detail=str(error),
        ) from None

    except Exception:
        logger.error(
            "Agent execution failed.",
            extra={"event": "agent_execution_failed"},
        )
        await _persist_failed_execution(
            request,
            "AgentExecutionError",
            (time.perf_counter() - start_time) * 1000,
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate a response."
        ) from None


@app.post("/chat/stream")
async def chat_stream(
    request: Request,
    body: ChatStreamRequest,
) -> StreamingResponse:
    start_time = time.perf_counter()
    clear_current_model_metadata()

    async def events() -> AsyncGenerator[str, None]:
        selected_agent: str | None = None
        first_token_ms: float | None = None
        latest_state: dict[str, object] | None = None
        metric_recorded = False
        completed = False

        def elapsed_ms() -> float:
            return round((time.perf_counter() - start_time) * 1000, 2)

        try:
            input_decision = validate_input(body.message)
            if not input_decision.allowed:
                selected_agent = "guardrail"
                answer = input_rejection_message(input_decision.reason)
                latency_ms = elapsed_ms()
                await _persist_stream_metric(
                    body,
                    agent=selected_agent,
                    status="rejected",
                    latency_ms=latency_ms,
                    error_type=input_decision.reason,
                )
                metric_recorded = True
                yield _sse_event(
                    "agent_selection",
                    {"agent": selected_agent},
                )
                yield _sse_event("answer_chunk", {"text": answer})
                yield _sse_event(
                    "metrics",
                    {
                        "status": "rejected",
                        "time_to_first_token_ms": None,
                        "total_latency_ms": latency_ms,
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                    },
                )
                yield _sse_event(
                    "completion",
                    {
                        "status": "rejected",
                        "agent": selected_agent,
                        "answer": answer,
                    },
                )
                completed = True
                return

            max_tool_iterations = get_max_tool_iterations()
            get_tavily_request_timeout()
            graph_config: RunnableConfig = {
                "configurable": {
                    "thread_id": body.session_id,
                    "agentflow_stream_model": True,
                },
                "recursion_limit": max_tool_iterations * 2 + 10,
            }
            history: list[AnyMessage] = []
            try:
                history = await _get_resume_history(
                    body.session_id,
                    graph_config,
                    max_messages=_get_max_history_turns() * 2,
                )
                await store_user_message(body.session_id, body.message)
            except DatabaseOperationError:
                logger.error(
                    "Database conversation operation failed.",
                    extra={"event": "database_operation_failed"},
                )

            if await request.is_disconnected():
                return

            graph_stream = agent_graph.astream(
                {
                    "session_id": body.session_id,
                    "question": body.message,
                    "provider": body.provider,
                    "model_provider": None,
                    "model_name": None,
                    "fallback_used": False,
                    "messages": [
                        *history,
                        HumanMessage(content=body.message),
                    ],
                    "tool_iterations": 0,
                },
                config=graph_config,
                stream_mode=["messages", "updates", "values"],
            )
            async for mode, chunk in graph_stream:
                if await request.is_disconnected():
                    await graph_stream.aclose()
                    return

                if mode == "updates" and isinstance(chunk, dict):
                    classifier_update = chunk.get("classifier")
                    if (
                        isinstance(classifier_update, dict)
                        and isinstance(classifier_update.get("agent"), str)
                    ):
                        selected_agent = classifier_update["agent"]
                        yield _sse_event(
                            "agent_selection",
                            {"agent": selected_agent},
                        )
                elif mode == "values" and isinstance(chunk, dict):
                    latest_state = chunk
                elif (
                    mode == "messages"
                    and selected_agent is not None
                    and isinstance(chunk, tuple)
                    and len(chunk) == 2
                ):
                    message_chunk, metadata = chunk
                    if (
                        not isinstance(message_chunk, AIMessageChunk)
                        or not isinstance(metadata, dict)
                        or metadata.get("langgraph_node") != selected_agent
                        or message_chunk.tool_call_chunks
                        or message_chunk.tool_calls
                    ):
                        continue
                    text = _visible_text(message_chunk.content)
                    if not text:
                        continue
                    if first_token_ms is None:
                        first_token_ms = elapsed_ms()
                    if not body.buffered:
                        yield _sse_event("answer_chunk", {"text": text})

            if latest_state is None:
                raise RuntimeError("Graph stream ended without a final state.")

            agent = latest_state.get("agent", selected_agent or "unknown")
            answer = latest_state.get("answer")
            if not isinstance(agent, str) or not isinstance(answer, str):
                raise RuntimeError("Graph stream returned an invalid final state.")
            if not validate_output(answer).allowed:
                answer = OUTPUT_REJECTION_ANSWER

            if body.buffered:
                yield _sse_event("answer_chunk", {"text": answer})
            model_metadata = _result_model_metadata(latest_state, body.provider)

            latency_ms = elapsed_ms()
            try:
                await store_assistant_response(body.session_id, answer)
            except DatabaseOperationError:
                logger.error(
                    "Database assistant response persistence failed.",
                    extra={"event": "database_persistence_failed"},
                )
            await _persist_stream_metric(
                body,
                agent=agent,
                status="completed",
                latency_ms=latency_ms,
                model_metadata=model_metadata,
                tool_iterations=int(latest_state.get("tool_iterations", 0)),
                input_tokens=latest_state.get("input_tokens"),
                output_tokens=latest_state.get("output_tokens"),
                total_tokens=latest_state.get("total_tokens"),
            )
            metric_recorded = True
            completed = True
            yield _sse_event(
                "metrics",
                {
                    "status": "completed",
                    "provider": getattr(model_metadata, "provider", None),
                    "model": getattr(model_metadata, "model", None),
                    "fallback_used": bool(
                        getattr(model_metadata, "fallback_used", False)
                    ),
                    "time_to_first_token_ms": first_token_ms,
                    "total_latency_ms": latency_ms,
                    "input_tokens": latest_state.get("input_tokens"),
                    "output_tokens": latest_state.get("output_tokens"),
                    "total_tokens": latest_state.get("total_tokens"),
                },
            )
            yield _sse_event(
                "completion",
                {
                    "status": "completed",
                    "agent": agent,
                    "answer": answer,
                },
            )
        except asyncio.CancelledError:
            if not metric_recorded:
                metric_recorded = True
                try:
                    await asyncio.shield(
                        _persist_stream_metric(
                            body,
                            agent=selected_agent or "unknown",
                            status="incomplete",
                            latency_ms=elapsed_ms(),
                            model_metadata=(
                                _result_model_metadata(
                                    latest_state,
                                    body.provider,
                                    allow_configured_fallback=False,
                                )
                                if latest_state
                                else get_current_model_metadata()
                            ),
                            error_type="ClientDisconnected",
                        )
                    )
                except asyncio.CancelledError:
                    pass
            raise
        except Exception as error:
            code, message = _safe_stream_error(error)
            logger.error(
                "Chat stream failed.",
                extra={
                    "event": code,
                    "error_type": type(error).__name__,
                },
            )
            if not metric_recorded:
                await _persist_stream_metric(
                    body,
                    agent=selected_agent or "unknown",
                    status="incomplete",
                    latency_ms=elapsed_ms(),
                    model_metadata=(
                        _result_model_metadata(
                            latest_state,
                            body.provider,
                            allow_configured_fallback=False,
                        )
                        if latest_state
                        else get_current_model_metadata()
                    ),
                    error_type=type(error).__name__,
                    tool_iterations=int(
                        latest_state.get("tool_iterations", 0)
                    )
                    if latest_state
                    else 0,
                )
                metric_recorded = True
            yield _sse_event(
                "metrics",
                {
                    "status": "incomplete",
                    "time_to_first_token_ms": first_token_ms,
                    "total_latency_ms": elapsed_ms(),
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                },
            )
            yield _sse_event(
                "error",
                {
                    "code": code,
                    "message": message,
                    "partial": not completed,
                },
            )
        finally:
            if not completed and not metric_recorded:
                await _persist_stream_metric(
                    body,
                    agent=selected_agent or "unknown",
                    status="incomplete",
                    latency_ms=elapsed_ms(),
                    model_metadata=get_current_model_metadata(),
                    error_type="ClientDisconnected",
                )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    try:
        result = await evaluate_answer(
            input=request.input,
            actual_output=request.actual_output,
            expected_output=request.expected_output,
        )
        try:
            await store_evaluation_result(
                result,
                input_text=request.input,
                actual_output=request.actual_output,
                expected_output=request.expected_output,
            )
        except DatabaseOperationError:
            logger.error(
                "Database evaluation persistence failed.",
                extra={"event": "database_persistence_failed"},
            )
        return result
    except EvaluationConfigurationError as error:
        logger.error(
            "DeepEval judge configuration is invalid.",
            extra={"event": "deepeval_configuration_invalid"},
        )
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from None


def _database_http_error() -> HTTPException:
    logger.error(
        "Database operation failed.",
        extra={"event": "database_operation_failed"},
    )
    return HTTPException(
        status_code=503,
        detail="Database service is unavailable.",
    )


@app.get("/conversations/{session_id}")
async def conversation_history(
    session_id: str,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    try:
        result = await retrieve_conversation(
            session_id=session_id,
            limit=limit,
            offset=offset,
        )
    except DatabaseOperationError:
        raise _database_http_error() from None
    if result is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return result


@app.get("/metrics")
async def execution_metrics(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    try:
        return await retrieve_metrics(limit=limit, offset=offset)
    except DatabaseOperationError:
        raise _database_http_error() from None


@app.get("/evaluations")
async def evaluations(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    try:
        return await retrieve_evaluations(limit=limit, offset=offset)
    except DatabaseOperationError:
        raise _database_http_error() from None