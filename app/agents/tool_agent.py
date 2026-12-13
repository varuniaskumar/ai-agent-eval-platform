import json
from collections.abc import Sequence
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from app.services.conversation_memory import get_recent_messages
from app.services.llm_service import (
    generate_tool_response,
    get_current_model_metadata,
)
from app.workflows.state import AgentState


def _current_turn_source_urls(
    messages: Sequence[AnyMessage],
    current_question: str,
) -> list[str]:
    current_turn_start = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
            and messages[index].content == current_question
        ),
        len(messages),
    )

    sources: list[str] = []
    for message in messages[current_turn_start + 1:]:
        if not isinstance(message, ToolMessage) or message.name != "web_search":
            continue
        if not isinstance(message.content, str):
            continue
        try:
            result = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if not isinstance(result, dict) or not isinstance(result.get("sources"), list):
            continue
        for source in result["sources"]:
            if not isinstance(source, str):
                continue
            parsed_url = urlparse(source)
            if (
                parsed_url.scheme in {"http", "https"}
                and parsed_url.netloc
                and source not in sources
            ):
                sources.append(source)
    return sources


async def run_agent_with_tools(
    state: AgentState,
    system_prompt: str,
    tools: Sequence[BaseTool],
    config: RunnableConfig | None = None,
) -> dict[str, object]:
    question = state["question"]
    messages = get_recent_messages(state.get("messages", []), question)
    configurable = config.get("configurable", {}) if config else {}
    response = await generate_tool_response(
        system_prompt,
        messages,
        tools,
        provider=state.get("provider"),
        stream=configurable.get("agentflow_stream_model") is True,
        config=config,
    )
    model_metadata = get_current_model_metadata()
    metadata_update: dict[str, object] = {}
    if model_metadata is not None:
        metadata_update = {
            "model_provider": model_metadata.provider,
            "model_name": model_metadata.model,
            "fallback_used": (
                state.get("fallback_used", False)
                or model_metadata.fallback_used
            ),
        }
    usage = getattr(response, "usage_metadata", None)
    input_tokens = (
        usage.get("input_tokens", 0)
        if isinstance(usage, dict)
        else 0
    )
    output_tokens = (
        usage.get("output_tokens", 0)
        if isinstance(usage, dict)
        else 0
    )
    total_tokens = (
        usage.get("total_tokens", input_tokens + output_tokens)
        if isinstance(usage, dict)
        else input_tokens + output_tokens
    )
    input_tokens += state.get("input_tokens", 0)
    output_tokens += state.get("output_tokens", 0)
    total_tokens += state.get("total_tokens", 0)

    if response.tool_calls:
        return {
            "messages": [response],
            "tool_iterations": state.get("tool_iterations", 0) + 1,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            **metadata_update,
        }

    answer = response.text
    sources = _current_turn_source_urls(state.get("messages", []), question)
    if sources:
        answer = f"{answer.rstrip()}\n\nSources:\n" + "\n".join(
            f"- {source}" for source in sources
        )
        response = AIMessage(content=answer)

    return {
        "answer": answer,
        "messages": [response],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        **metadata_update,
    }
