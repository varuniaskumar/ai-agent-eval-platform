from functools import partial
import logging

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages import HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.analysis_agent import analysis_agent
from app.agents.general_agent import general_agent
from app.agents.support_agent import support_agent
from app.agents.technical_agent import technical_agent
from app.tools.config import get_max_tool_iterations
from app.tools.registry import get_agent_tools
from app.guardrails.input_guardrails import (
    input_rejection_message,
    validate_input,
    validate_tool_authorization,
)
from app.guardrails.output_guardrails import validate_output
from app.workflows.router import classify_query, route_agent
from app.workflows.state import AgentState

logger = logging.getLogger(__name__)

OUTPUT_REJECTION_ANSWER = (
    "I couldn't provide that response because it did not pass the "
    "application's output checks."
)


def input_guardrail(state: AgentState) -> dict[str, object]:
    decision = validate_input(state.get("question"))
    if decision.allowed:
        return {"input_rejected": False}

    messages = state.get("messages", [])
    removals = []
    for message in reversed(messages):
        if (
            isinstance(message, HumanMessage)
            and message.content == state.get("question")
            and message.id is not None
        ):
            removals.append(RemoveMessage(id=message.id))
            break

    logger.warning(
        "Input rejected by guardrail.",
        extra={
            "event": "input_guardrail_rejected",
            "agent": "guardrail",
            "reason": decision.reason or "invalid_input",
        },
    )
    rejection_answer = input_rejection_message(decision.reason)
    return {
        "input_rejected": True,
        "agent": "guardrail",
        "question": "",
        "answer": rejection_answer,
        "messages": [
            *removals,
            AIMessage(content=rejection_answer),
        ],
    }


def route_input_guardrail(state: AgentState) -> str:
    return "reject" if state.get("input_rejected") else "continue"


def output_guardrail(state: AgentState) -> dict[str, object]:
    decision = validate_output(state.get("answer"))
    if decision.allowed:
        return {}

    logger.warning(
        "Output rejected by guardrail.",
        extra={
            "event": "output_guardrail_rejected",
            "agent": state.get("agent", "unknown"),
            "reason": decision.reason or "invalid_output",
        },
    )
    messages = state.get("messages", [])
    updates = []
    if messages and isinstance(messages[-1], AIMessage):
        if messages[-1].id is not None:
            updates.append(RemoveMessage(id=messages[-1].id))
    updates.append(AIMessage(content=OUTPUT_REJECTION_ANSWER))
    return {
        "answer": OUTPUT_REJECTION_ANSWER,
        "messages": updates,
    }


def route_tool_calls(
    state: AgentState,
    agent_name: str,
) -> str:
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage):
        return "done"

    tool_calls = messages[-1].tool_calls
    if not tool_calls:
        return "done"

    if state.get("tool_iterations", 0) > get_max_tool_iterations():
        return "limit"

    allowed_names = {tool.name for tool in get_agent_tools(agent_name)}
    requested_names = [call["name"] for call in tool_calls]
    if not validate_tool_authorization(requested_names, allowed_names):
        return "unsupported"

    return "tools"


def reject_unsupported_tool_calls(
    state: AgentState,
    agent_name: str,
) -> dict[str, list[ToolMessage]]:
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage):
        return {"messages": []}

    allowed_names = {tool.name for tool in get_agent_tools(agent_name)}
    available = ", ".join(sorted(allowed_names)) or "none"
    tool_messages = []
    for call in messages[-1].tool_calls:
        tool_name = call.get("name")
        if isinstance(tool_name, str) and tool_name in allowed_names:
            content = (
                "No tool was executed because another requested tool was "
                "unsupported. Retry only with tools available to this agent."
            )
        elif not isinstance(tool_name, str):
            tool_name = "unsupported_tool"
            content = "The model requested an invalid tool name."
        else:
            content = (
                f"Tool '{tool_name}' is not available to this agent. "
                f"Available tools: {available}."
            )
        tool_messages.append(
            ToolMessage(
                content=content,
                name=tool_name,
                tool_call_id=call["id"],
                status="error",
            )
        )
    return {"messages": tool_messages}


def tool_iteration_limit(state: AgentState) -> dict[str, object]:
    messages = state.get("messages", [])
    answer = (
        "I couldn't complete this request within the configured tool-call "
        "limit. Please try a more focused request."
    )
    tool_messages: list[ToolMessage] = []
    if messages and isinstance(messages[-1], AIMessage):
        tool_messages = [
            ToolMessage(
                content=(
                    "This call was not executed because the tool-call limit "
                    "was reached."
                ),
                name=call["name"],
                tool_call_id=call["id"],
                status="error",
            )
            for call in messages[-1].tool_calls
        ]
    return {
        "answer": answer,
        "messages": [*tool_messages, AIMessage(content=answer)],
    }


def _build_tool_node(agent_name: str):
    async def execute_tools(
        state: AgentState,
        config: RunnableConfig,
    ) -> dict[str, object]:
        from langgraph.prebuilt import ToolNode

        node = ToolNode(
            get_agent_tools(agent_name),
            handle_tool_errors=(
                "Tool execution failed. Check the arguments and try again."
            ),
        )
        return await node.ainvoke(state, config=config)

    return execute_tools


workflow = StateGraph(AgentState)

workflow.add_node("input_guardrail", input_guardrail)
workflow.add_node("classifier", classify_query)
workflow.add_node("technical", technical_agent)
workflow.add_node("analysis", analysis_agent)
workflow.add_node("support", support_agent)
workflow.add_node("general", general_agent)
workflow.add_node("tool_iteration_limit", tool_iteration_limit)
workflow.add_node("output_guardrail", output_guardrail)

workflow.add_edge(START, "input_guardrail")
workflow.add_conditional_edges(
    "input_guardrail",
    route_input_guardrail,
    {
        "continue": "classifier",
        "reject": END,
    },
)
workflow.add_conditional_edges(
    "classifier",
    route_agent,
    {
        "technical": "technical",
        "analysis": "analysis",
        "support": "support",
        "general": "general",
    },
)

for agent_name in ("technical", "analysis", "support", "general"):
    tools_node_name = f"{agent_name}_tools"
    unsupported_node_name = f"{agent_name}_unsupported_tools"

    workflow.add_node(tools_node_name, _build_tool_node(agent_name))
    workflow.add_node(
        unsupported_node_name,
        partial(
            reject_unsupported_tool_calls,
            agent_name=agent_name,
        ),
    )
    workflow.add_conditional_edges(
        agent_name,
        partial(route_tool_calls, agent_name=agent_name),
        {
            "tools": tools_node_name,
            "unsupported": unsupported_node_name,
            "limit": "tool_iteration_limit",
            "done": "output_guardrail",
        },
    )
    workflow.add_edge(tools_node_name, agent_name)
    workflow.add_edge(unsupported_node_name, agent_name)

workflow.add_edge("tool_iteration_limit", "output_guardrail")
workflow.add_edge("output_guardrail", END)

agent_graph = workflow.compile(checkpointer=InMemorySaver())
