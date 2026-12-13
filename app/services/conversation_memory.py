import os
from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage


DEFAULT_MAX_HISTORY_TURNS = 5
MAX_HISTORY_TURNS_ENV = "AGENTFLOW_MAX_HISTORY_TURNS"


def _get_max_history_turns() -> int:
    value = os.getenv(
        MAX_HISTORY_TURNS_ENV,
        str(DEFAULT_MAX_HISTORY_TURNS),
    )

    try:
        max_turns = int(value)
    except ValueError as error:
        raise ValueError(
            f"{MAX_HISTORY_TURNS_ENV} must be a non-negative integer."
        ) from error

    if max_turns < 0:
        raise ValueError(
            f"{MAX_HISTORY_TURNS_ENV} must be a non-negative integer."
        )

    return max_turns


def get_recent_history(
    messages: Sequence[AnyMessage],
    current_question: str,
) -> list[AnyMessage]:
    history = list(messages)

    if (
        history
        and isinstance(history[-1], HumanMessage)
        and history[-1].content == current_question
    ):
        history.pop()

    max_turns = _get_max_history_turns()
    if max_turns == 0:
        return []

    human_turn_starts = [
        index
        for index, message in enumerate(history)
        if isinstance(message, HumanMessage)
    ]

    if len(human_turn_starts) > max_turns:
        history = history[human_turn_starts[-max_turns]:]

    return history


def get_recent_messages(
    messages: Sequence[AnyMessage],
    current_question: str,
) -> list[AnyMessage]:
    conversation = list(messages)
    current_turn_start = next(
        (
            index
            for index in range(len(conversation) - 1, -1, -1)
            if isinstance(conversation[index], HumanMessage)
            and conversation[index].content == current_question
        ),
        None,
    )

    if current_turn_start is None:
        conversation.append(HumanMessage(content=current_question))
        current_turn_start = len(conversation) - 1

    max_turns = _get_max_history_turns()
    if max_turns == 0:
        return conversation[current_turn_start:]

    prior_turn_starts = [
        index
        for index, message in enumerate(conversation[:current_turn_start])
        if isinstance(message, HumanMessage)
    ]
    if len(prior_turn_starts) > max_turns:
        return conversation[prior_turn_starts[-max_turns]:]

    return conversation
