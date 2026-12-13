from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database.connection import get_async_session
from app.database.models import (
    Conversation,
    Evaluation,
    ExecutionMetric,
    Message,
    utc_now,
)
from app.schemas.evaluation import EvaluationResponse


class DatabaseOperationError(RuntimeError):
    """Raised when a database operation fails."""


async def create_conversation(session_id: str) -> int:
    try:
        async with get_async_session() as session:
            if session is None:
                raise DatabaseOperationError("Database is not configured.")
            async with session.begin():
                conversation = await _get_or_create_conversation(session, session_id)
                conversation_id = conversation.id
            return conversation_id
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None


async def _get_or_create_conversation(
    session: AsyncSession,
    session_id: str,
) -> Conversation:
    result = await session.execute(
        select(Conversation)
        .where(Conversation.session_id == session_id)
        .with_for_update()
        .limit(1)
    )
    conversation = result.scalar_one_or_none()
    if conversation is None:
        conversation = Conversation(session_id=session_id)
        session.add(conversation)
        await session.flush()
    return conversation


async def store_user_message(session_id: str, content: str) -> int | None:
    try:
        async with get_async_session() as session:
            if session is None:
                return None
            async with session.begin():
                conversation = await _get_or_create_conversation(session, session_id)
                sequence = await _next_message_sequence(session, conversation.id)
                conversation.updated_at = utc_now()
                message = Message(
                    conversation_id=conversation.id,
                    role="user",
                    content=content,
                    sequence=sequence,
                )
                session.add(message)
                await session.flush()
                message_id = message.id
            return message_id
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None


async def store_assistant_response(
    session_id: str,
    content: str,
) -> int | None:
    try:
        async with get_async_session() as session:
            if session is None:
                return None
            async with session.begin():
                conversation = await _get_or_create_conversation(session, session_id)
                sequence = await _next_message_sequence(session, conversation.id)
                conversation.updated_at = utc_now()
                message = Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=content,
                    sequence=sequence,
                )
                session.add(message)
                await session.flush()
                message_id = message.id
            return message_id
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None


async def _next_message_sequence(
    session: AsyncSession,
    conversation_id: int,
) -> int:
    result = await session.execute(
        select(Message.sequence)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.sequence.desc())
        .limit(1)
    )
    sequence = result.scalar_one_or_none()
    return 1 if sequence is None else sequence + 1


async def get_session_history(
    session_id: str,
    max_messages: int,
) -> list[HumanMessage | AIMessage]:
    try:
        async with get_async_session() as session:
            if session is None:
                return []
            conversation_result = await session.execute(
                select(Conversation)
                .where(Conversation.session_id == session_id)
                .limit(1)
            )
            conversation = conversation_result.scalar_one_or_none()
            if conversation is None:
                return []

            result = await session.execute(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.sequence.desc(), Message.id.desc())
                .limit(max_messages)
            )
            messages = list(reversed(result.scalars().all()))
            return [
                HumanMessage(content=message.content)
                if message.role == "user"
                else AIMessage(content=message.content)
                for message in messages
            ]
    except SQLAlchemyError:
        raise DatabaseOperationError("Database history could not be loaded.") from None


async def retrieve_conversation(
    session_id: str,
    limit: int,
    offset: int,
) -> dict[str, object] | None:
    try:
        async with get_async_session() as session:
            if session is None:
                raise DatabaseOperationError("Database is not configured.")
            conversation_result = await session.execute(
                select(Conversation)
                .where(Conversation.session_id == session_id)
                .limit(1)
            )
            conversation = conversation_result.scalar_one_or_none()
            if conversation is None:
                return None

            total = await session.scalar(
                select(func.count())
                .select_from(Message)
                .where(Message.conversation_id == conversation.id)
            )
            result = await session.execute(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.sequence.asc(), Message.id.asc())
                .limit(limit)
                .offset(offset)
            )
            messages = result.scalars().all()
            return {
                "session_id": conversation.session_id,
                "created_at": conversation.created_at,
                "updated_at": conversation.updated_at,
                "total": total,
                "limit": limit,
                "offset": offset,
                "messages": [
                    {
                        "id": message.id,
                        "role": message.role,
                        "content": message.content,
                        "sequence": message.sequence,
                        "created_at": message.created_at,
                    }
                    for message in messages
                ],
            }
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None


async def store_evaluation_result(
    evaluation: EvaluationResponse,
    session_id: str | None = None,
    input_text: str | None = None,
    actual_output: str | None = None,
    expected_output: str | None = None,
) -> int | None:
    try:
        async with get_async_session() as session:
            if session is None:
                return None
            async with session.begin():
                conversation = None
                if session_id:
                    conversation = await _get_or_create_conversation(session, session_id)
                    conversation.updated_at = utc_now()
                row = Evaluation(
                    conversation_id=conversation.id if conversation else None,
                    input_text=input_text or "",
                    actual_output=actual_output or "",
                    expected_output=expected_output or "",
                    status=evaluation.status,
                    passed=evaluation.passed,
                    answer_relevancy_score=evaluation.answer_relevancy.score,
                    answer_relevancy_passed=evaluation.answer_relevancy.passed,
                    answer_relevancy_reason=evaluation.answer_relevancy.reason,
                    answer_quality_score=evaluation.answer_quality.score,
                    answer_quality_passed=evaluation.answer_quality.passed,
                    answer_quality_reason=evaluation.answer_quality.reason,
                    judge_model=evaluation.judge_model,
                    evaluation_latency_ms=evaluation.evaluation_latency_ms,
                )
                session.add(row)
                await session.flush()
                evaluation_id = row.id
            return evaluation_id
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None


async def store_execution_metric(
    session_id: str,
    agent: str,
    provider: str | None,
    model: str | None,
    fallback_used: bool,
    latency_ms: float,
    status: str,
    tool_iterations: int,
    error_type: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
) -> int | None:
    try:
        async with get_async_session() as session:
            if session is None:
                return None
            async with session.begin():
                conversation = await _get_or_create_conversation(session, session_id)
                conversation.updated_at = utc_now()
                row = ExecutionMetric(
                    conversation_id=conversation.id,
                    agent=agent,
                    provider=provider,
                    model=model,
                    fallback_used=fallback_used,
                    latency_ms=latency_ms,
                    status=status,
                    tool_iterations=tool_iterations,
                    error_type=error_type,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                )
                session.add(row)
                await session.flush()
                metric_id = row.id
            return metric_id
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None


async def retrieve_evaluations(limit: int, offset: int) -> dict[str, object]:
    try:
        async with get_async_session() as session:
            if session is None:
                raise DatabaseOperationError("Database is not configured.")
            total = await session.scalar(select(func.count()).select_from(Evaluation))
            result = await session.execute(
                select(Evaluation)
                .options(selectinload(Evaluation.conversation))
                .order_by(Evaluation.created_at.desc(), Evaluation.id.desc())
                .limit(limit)
                .offset(offset)
            )
            rows = result.scalars().all()
            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "evaluations": [
                    {
                        "id": row.id,
                        "session_id": row.conversation.session_id
                        if row.conversation
                        else None,
                        "status": row.status,
                        "passed": row.passed,
                        "answer_relevancy_score": row.answer_relevancy_score,
                        "answer_relevancy_passed": row.answer_relevancy_passed,
                        "answer_relevancy_reason": row.answer_relevancy_reason,
                        "answer_quality_score": row.answer_quality_score,
                        "answer_quality_passed": row.answer_quality_passed,
                        "answer_quality_reason": row.answer_quality_reason,
                        "judge_model": row.judge_model,
                        "evaluation_latency_ms": row.evaluation_latency_ms,
                        "created_at": row.created_at,
                    }
                    for row in rows
                ],
            }
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None


async def retrieve_metrics(limit: int, offset: int) -> dict[str, object]:
    try:
        async with get_async_session() as session:
            if session is None:
                raise DatabaseOperationError("Database is not configured.")
            total = await session.scalar(
                select(func.count()).select_from(ExecutionMetric)
            )
            result = await session.execute(
                select(ExecutionMetric)
                .options(selectinload(ExecutionMetric.conversation))
                .order_by(ExecutionMetric.created_at.desc(), ExecutionMetric.id.desc())
                .limit(limit)
                .offset(offset)
            )
            rows = result.scalars().all()
            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "metrics": [
                    {
                        "id": row.id,
                        "session_id": row.conversation.session_id
                        if row.conversation
                        else None,
                        "agent": row.agent,
                        "provider": row.provider,
                        "model": row.model,
                        "fallback_used": row.fallback_used,
                        "latency_ms": row.latency_ms,
                        "status": row.status,
                        "error_type": row.error_type,
                        "tool_iterations": row.tool_iterations,
                        "input_tokens": row.input_tokens,
                        "output_tokens": row.output_tokens,
                        "total_tokens": row.total_tokens,
                        "created_at": row.created_at,
                    }
                    for row in rows
                ],
            }
    except SQLAlchemyError as error:
        raise DatabaseOperationError(type(error).__name__) from None
