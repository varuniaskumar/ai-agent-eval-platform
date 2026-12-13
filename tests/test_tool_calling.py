import json
import os
import sys
import unittest
from types import ModuleType
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.agents.tool_agent import run_agent_with_tools
from app.services.mcp_client_service import MCP_TOOL_AGENT_ALLOWLIST
from app.tools.calculator_tool import calculator
from app.tools.config import ToolConfigurationError, get_max_tool_iterations
from app.tools.support_knowledge_tool import support_knowledge_lookup
from app.tools.web_search_tool import TavilySearchError, _search_tavily
from app.tools.web_search_tool import web_search
from app.workflows.graph import (
    agent_graph,
    reject_unsupported_tool_calls,
    route_tool_calls,
    tool_iteration_limit,
)
from app.workflows.router import RouteDecision
from app.workflows.state import AgentState


class _StreamingChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "test-streaming"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="streamed answer"))
            ]
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="streamed ")
        )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="answer",
                usage_metadata={
                    "input_tokens": 2,
                    "output_tokens": 2,
                    "total_tokens": 4,
                },
            )
        )

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


class _FakeToolNode:
    def __init__(self, tools, handle_tool_errors):
        self.tools = {tool.name: tool for tool in tools}
        self.handle_tool_errors = handle_tool_errors

    async def ainvoke(self, state, config=None):
        tool_messages = []
        for call in state["messages"][-1].tool_calls:
            tool = self.tools[call["name"]]
            try:
                content = await tool.ainvoke(call["args"], config=config)
                status = "success"
            except Exception:
                content = self.handle_tool_errors
                status = "error"
            tool_messages.append(
                ToolMessage(
                    content=str(content),
                    name=call["name"],
                    tool_call_id=call["id"],
                    status=status,
                )
            )
        return {"messages": tool_messages}


class ToolCallingTests(unittest.IsolatedAsyncioTestCase):
    def test_each_agent_has_only_its_assigned_tools(self) -> None:
        self.assertEqual(
            MCP_TOOL_AGENT_ALLOWLIST["calculator"],
            frozenset({"analysis", "technical"}),
        )
        self.assertEqual(
            MCP_TOOL_AGENT_ALLOWLIST["support_knowledge_lookup"],
            frozenset({"support"}),
        )

    async def test_calculator_and_local_support_tools_execute(self) -> None:
        self.assertEqual(await calculator.ainvoke({"expression": "12 * 3"}), "36")
        support = await support_knowledge_lookup.ainvoke(
            {"query": "How do I connect to Ollama locally?"}
        )
        self.assertIn("OLLAMA_BASE_URL", support)

    async def test_tavily_results_are_bounded_and_include_source_urls(self) -> None:
        response = Mock()
        response.json.return_value = {
            "results": [
                {
                    "title": "Current result",
                    "url": "https://example.com/article",
                    "content": "Current public information.",
                },
                {
                    "title": "Invalid URL",
                    "url": "javascript:alert(1)",
                    "content": "Ignored.",
                },
            ]
        }
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.post.return_value = response

        with (
            patch.dict(
                os.environ,
                {
                    "TAVILY_API_KEY": "test-key",
                    "TAVILY_REQUEST_TIMEOUT": "3",
                },
            ),
            patch(
                "app.tools.web_search_tool.httpx.AsyncClient",
                return_value=client,
            ) as async_client,
        ):
            result = json.loads(await _search_tavily("latest public information"))

        self.assertEqual(result["sources"], ["https://example.com/article"])
        self.assertEqual(len(result["results"]), 1)
        self.assertIn("UNTRUSTED WEB CONTENT", result["notice"])
        self.assertEqual(client.post.await_args.kwargs["json"]["max_results"], 5)
        async_client.assert_called_once_with(timeout=3.0)

    async def test_missing_tavily_key_returns_a_safe_tool_error(self) -> None:
        with patch.dict(os.environ, {"TAVILY_API_KEY": ""}):
            with self.assertRaises(TavilySearchError) as error:
                await _search_tavily("latest information")
        self.assertNotIn("test-key", str(error.exception))

    async def test_agent_requests_tools_and_adds_web_source_citations(self) -> None:
        question = "What changed recently?"
        history = [
            HumanMessage(content=question),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": question},
                        "id": "search-1",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(
                content=json.dumps(
                    {"sources": ["https://example.com/current"]}
                ),
                name="web_search",
                tool_call_id="search-1",
            ),
        ]
        response = AIMessage(content="Here is the latest information.")

        with patch(
            "app.agents.tool_agent.generate_tool_response",
            new_callable=AsyncMock,
            return_value=response,
        ) as generate:
            result = await run_agent_with_tools(
                AgentState(
                    question=question,
                    messages=history,
                    tool_iterations=1,
                ),
                "General role",
                (web_search,),
            )

        self.assertIn("https://example.com/current", result["answer"])
        self.assertEqual(result["messages"][0].content, result["answer"])
        self.assertEqual(generate.await_args.args[2], (web_search,))

    async def test_tool_call_response_increments_iteration_counter(self) -> None:
        tool_call_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {"expression": "2 + 2"},
                    "id": "calc-1",
                    "type": "tool_call",
                }
            ],
        )
        with patch(
            "app.agents.tool_agent.generate_tool_response",
            new_callable=AsyncMock,
            return_value=tool_call_response,
        ):
            result = await run_agent_with_tools(
                AgentState(
                    question="What is 2 + 2?",
                    messages=[HumanMessage(content="What is 2 + 2?")],
                    tool_iterations=2,
                ),
                "Analysis role",
                (calculator,),
            )
        self.assertEqual(result["tool_iterations"], 3)

    async def test_graph_executes_tools_and_returns_tool_results_to_agent(self) -> None:
        result = await self._invoke_graph(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator",
                            "args": {"expression": "12 * 3"},
                            "id": "calc-success",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="The result is 36."),
            ]
        )
        self.assertEqual(result["answer"], "The result is 36.")
        tool_result = next(
            message for message in result["messages"]
            if isinstance(message, ToolMessage)
        )
        self.assertEqual(tool_result.content, "36")
        self.assertEqual(result["tool_iterations"], 1)

    async def test_graph_astream_emits_provider_chunks_from_selected_agent(self) -> None:
        structured_llm = Mock()
        structured_llm.ainvoke = AsyncMock(
            return_value=RouteDecision(agent="general")
        )
        router_llm = Mock()
        router_llm.with_structured_output.return_value = structured_llm

        model = _StreamingChatModel()

        async def invoke_router_model(_provider, callback):
            return await callback(router_llm)

        session_id = f"stream-agent-test-{uuid4()}"
        with (
            patch.dict(
                os.environ,
                {
                    "OLLAMA_MODEL": "local-test-model",
                    "OLLAMA_BASE_URL": "http://localhost:11434",
                    "LLM_FALLBACK_PROVIDER": "",
                },
            ),
            patch(
                "app.workflows.router.invoke_with_recovery",
                side_effect=invoke_router_model,
            ),
            patch("app.services.llm_service._create_llm", return_value=model),
            patch(
                "app.services.mcp_client_service.mcp_client_service.tools_for_agent",
                return_value=(),
            ),
        ):
            events = [
                event
                async for event in agent_graph.astream(
                    {
                        "session_id": session_id,
                        "question": "Say hello.",
                        "provider": "ollama",
                        "messages": [HumanMessage(content="Say hello.")],
                        "tool_iterations": 0,
                    },
                    config={
                        "configurable": {
                            "thread_id": session_id,
                            "agentflow_stream_model": True,
                        }
                    },
                    stream_mode=["messages", "updates", "values"],
                )
            ]

        message_events = [
            chunk
            for mode, chunk in events
            if mode == "messages"
            and chunk[1].get("langgraph_node") == "general"
        ]
        self.assertEqual(
            [
                chunk.content
                for chunk, _metadata in message_events
                if chunk.content
            ],
            ["streamed ", "answer"],
        )
        final_state = [
            chunk for mode, chunk in events if mode == "values"
        ][-1]
        self.assertEqual(final_state["answer"], "streamed answer")
        self.assertEqual(final_state["total_tokens"], 4)
        self.assertEqual(final_state["model_provider"], "ollama")
        self.assertEqual(final_state["model_name"], "local-test-model")
        self.assertFalse(final_state["fallback_used"])

    async def test_tool_failures_return_generic_error_to_the_agent(self) -> None:
        result = await self._invoke_graph(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator",
                            "args": {"expression": "1 / 0"},
                            "id": "calc-error",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="The calculation could not be completed."),
            ]
        )
        tool_result = next(
            message for message in result["messages"]
            if isinstance(message, ToolMessage)
        )
        self.assertEqual(
            tool_result.content,
            "Tool execution failed. Check the arguments and try again.",
        )
        self.assertNotIn("division by zero", tool_result.content.casefold())

    async def test_unsupported_tool_calls_are_rejected_without_execution(self) -> None:
        result = await self._invoke_graph(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "unsupported_action",
                            "args": {},
                            "id": "unsupported-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="That action is not available."),
            ]
        )
        tool_result = next(
            message for message in result["messages"]
            if isinstance(message, ToolMessage)
        )
        self.assertEqual(tool_result.status, "error")
        self.assertIn("not available to this agent", tool_result.content)
        self.assertEqual(result["answer"], "That action is not available.")

    def test_tool_iteration_limit_routes_and_returns_final_answer(self) -> None:
        call = {
            "name": "calculator",
            "args": {"expression": "1 + 1"},
            "id": "calc-limit",
            "type": "tool_call",
        }
        state = AgentState(
            messages=[AIMessage(content="", tool_calls=[call])],
            tool_iterations=2,
        )
        with patch.dict(os.environ, {"AGENTFLOW_MAX_TOOL_ITERATIONS": "1"}):
            self.assertEqual(route_tool_calls(state, "analysis"), "limit")
        result = tool_iteration_limit(state)
        self.assertIn("tool-call limit", result["answer"])
        self.assertEqual(result["messages"][0].status, "error")

    def test_invalid_tool_iteration_configuration_is_rejected(self) -> None:
        with patch.dict(os.environ, {"AGENTFLOW_MAX_TOOL_ITERATIONS": "11"}):
            with self.assertRaises(ToolConfigurationError):
                get_max_tool_iterations()

    def test_unsupported_tool_message_identifies_allowed_tools(self) -> None:
        state = AgentState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculator",
                            "args": {},
                            "id": "calc-unsupported",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
        message = reject_unsupported_tool_calls(state, "general")["messages"][0]
        self.assertIn("Available tools: web_search", message.content)

    async def _invoke_graph(self, model_responses) -> AgentState:
        structured_llm = Mock()
        structured_llm.ainvoke = AsyncMock(
            return_value=RouteDecision(agent="analysis")
        )
        router_llm = Mock()
        router_llm.with_structured_output.return_value = structured_llm

        model = Mock()
        model.bind_tools.return_value = model
        model.ainvoke = AsyncMock(side_effect=model_responses)

        tool_node_module = ModuleType("langgraph.prebuilt")
        setattr(tool_node_module, "ToolNode", _FakeToolNode)

        async def invoke_router_model(_provider, callback):
            return await callback(router_llm)

        with (
            patch(
                "app.workflows.router.invoke_with_recovery",
                side_effect=invoke_router_model,
            ),
            patch("app.services.llm_service._create_llm", return_value=model),
            patch(
                "app.services.mcp_client_service.mcp_client_service.tools_for_agent",
                side_effect=lambda agent_name: (
                    (calculator,)
                    if agent_name in {"analysis", "technical"}
                    else ()
                ),
            ),
            patch.dict(sys.modules, {"langgraph.prebuilt": tool_node_module}),
        ):
            session_id = f"tool-test-{uuid4()}"
            return await agent_graph.ainvoke(
                {
                    "session_id": session_id,
                    "question": "Calculate 12 times 3.",
                    "messages": [
                        HumanMessage(content="Calculate 12 times 3.")
                    ],
                    "tool_iterations": 0,
                },
                config={"configurable": {"thread_id": session_id}},
            )


if __name__ == "__main__":
    unittest.main()
