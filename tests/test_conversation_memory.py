import os
import unittest
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from app.schemas.chat import ChatRequest
from app.services.conversation_memory import get_recent_history
from app.workflows.graph import agent_graph
from app.workflows.router import RouteDecision
from app.workflows.state import AgentState


class ConversationMemoryTests(unittest.IsolatedAsyncioTestCase):
    def test_chat_request_requires_a_session_id(self) -> None:
        with self.assertRaises(ValidationError):
            ChatRequest(message="Hello")

    async def test_follow_up_passes_prior_turn_to_classifier_and_agent(self) -> None:
        session_id = f"follow-up-{uuid4()}"
        llm = Mock()
        structured_llm = Mock()
        structured_llm.ainvoke = AsyncMock(
            side_effect=[
                RouteDecision(agent="general"),
                RouteDecision(agent="general"),
            ]
        )
        llm.with_structured_output.return_value = structured_llm
        response = AsyncMock(
            side_effect=[
                AIMessage(content="I will remember that."),
                AIMessage(content="Your project is AgentFlow."),
            ]
        )

        with (
            patch(
                "app.services.llm_service._create_llm",
                return_value=llm,
            ),
            patch("app.agents.tool_agent.generate_tool_response", response),
        ):
            await self._invoke(
                session_id,
                "My project is AgentFlow.",
            )
            result = await self._invoke(
                session_id,
                "What is my project called?",
            )

        classifier_messages = structured_llm.ainvoke.await_args_list[1].args[0]
        self.assertIn(
            "My project is AgentFlow.",
            [message.content for message in classifier_messages
             if isinstance(message, HumanMessage)],
        )
        self.assertIn(
            "I will remember that.",
            [message.content for message in classifier_messages
             if isinstance(message, AIMessage)],
        )

        agent_history = response.await_args_list[1].args[1]
        self.assertEqual(
            [message.content for message in agent_history],
            [
                "My project is AgentFlow.",
                "I will remember that.",
                "What is my project called?",
            ],
        )
        self.assertEqual(result["answer"], "Your project is AgentFlow.")

    async def test_different_sessions_do_not_share_history(self) -> None:
        first_session = f"session-a-{uuid4()}"
        second_session = f"session-b-{uuid4()}"
        llm = Mock()
        structured_llm = Mock()
        structured_llm.ainvoke = AsyncMock(
            side_effect=[
                RouteDecision(agent="general"),
                RouteDecision(agent="general"),
            ]
        )
        llm.with_structured_output.return_value = structured_llm
        response = AsyncMock(
            side_effect=[
                AIMessage(content="Nice to meet you, Mira."),
                AIMessage(content="I don't know yet."),
            ]
        )

        with (
            patch(
                "app.services.llm_service._create_llm",
                return_value=llm,
            ),
            patch("app.agents.tool_agent.generate_tool_response", response),
        ):
            await self._invoke(first_session, "My name is Mira.")
            await self._invoke(second_session, "What is my name?")

        classifier_messages = structured_llm.ainvoke.await_args_list[1].args[0]
        self.assertNotIn(
            "My name is Mira.",
            [message.content for message in classifier_messages
             if isinstance(message, HumanMessage)],
        )
        self.assertEqual(
            [message.content for message in response.await_args_list[1].args[1]],
            ["What is my name?"],
        )

    def test_history_limit_uses_configured_recent_turn_count(self) -> None:
        messages = [
            HumanMessage(content="Earlier question"),
            AIMessage(content="Earlier answer"),
            HumanMessage(content="Recent question"),
            AIMessage(content="Recent answer"),
            HumanMessage(content="Current question"),
        ]

        with patch.dict(os.environ, {"AGENTFLOW_MAX_HISTORY_TURNS": "1"}):
            history = get_recent_history(messages, "Current question")

        self.assertEqual(
            [message.content for message in history],
            ["Recent question", "Recent answer"],
        )

    async def _invoke(self, session_id: str, question: str) -> AgentState:
        return await agent_graph.ainvoke(
            {
                "session_id": session_id,
                "question": question,
                "messages": [HumanMessage(content=question)],
            },
            config={"configurable": {"thread_id": session_id}},
        )
