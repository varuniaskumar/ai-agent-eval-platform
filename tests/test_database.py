import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from app.database.connection import get_database_url
from app.database.models import (
    Evaluation,
    ExecutionMetric,
    Message,
)


class DatabaseConfigurationTests(unittest.TestCase):
    def test_database_url_requires_asyncmy_and_is_not_returned_for_placeholder(self) -> None:
        with patch.dict(
            os.environ,
            {"DATABASE_URL": "mysql+asyncmy://user:password@localhost/agentflow"},
            clear=True,
        ):
            self.assertEqual(
                get_database_url(),
                "mysql+asyncmy://user:password@localhost/agentflow",
            )

        with patch.dict(
            os.environ,
            {"DATABASE_URL": "mysql+asyncmy://agentflow_user:YOUR_PASSWORD@localhost/agentflow"},
            clear=True,
        ):
            self.assertIsNone(get_database_url())

    def test_database_models_use_primary_keys_foreign_keys_and_indexes(self) -> None:
        self.assertIn("conversation_id", Message.__table__.c)
        self.assertIn("conversation_id", Evaluation.__table__.c)
        self.assertIn("conversation_id", ExecutionMetric.__table__.c)
        self.assertIn(
            "ix_messages_conversation_sequence",
            {index.name for index in Message.__table__.indexes},
        )
        self.assertIn(
            "ix_evaluations_created_at",
            {index.name for index in Evaluation.__table__.indexes},
        )
        self.assertIn(
            "ix_execution_metrics_created_at",
            {index.name for index in ExecutionMetric.__table__.indexes},
        )


class SessionResumeHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_database_history_is_loaded_when_graph_checkpoint_is_empty(self) -> None:
        from app.main import _get_resume_history

        config = {"configurable": {"thread_id": "resumed-session"}}
        restored_history = [
            HumanMessage(content="Earlier question"),
            AIMessage(content="Earlier answer"),
        ]
        with (
            patch(
                "app.main.agent_graph.aget_state",
                new_callable=AsyncMock,
                return_value=SimpleNamespace(values={}),
            ),
            patch(
                "app.main.get_session_history",
                new_callable=AsyncMock,
                return_value=restored_history,
            ) as get_session_history,
        ):
            history = await _get_resume_history(
                "resumed-session",
                config,
                max_messages=10,
            )

        self.assertEqual(history, restored_history)
        get_session_history.assert_awaited_once_with(
            "resumed-session",
            max_messages=10,
        )

    async def test_existing_graph_checkpoint_is_not_duplicated_from_database(self) -> None:
        from app.main import _get_resume_history

        config = {"configurable": {"thread_id": "active-session"}}
        checkpoint_messages = [HumanMessage(content="Already in checkpoint")]
        with (
            patch(
                "app.main.agent_graph.aget_state",
                new_callable=AsyncMock,
                return_value=SimpleNamespace(
                    values={"messages": checkpoint_messages}
                ),
            ),
            patch(
                "app.main.get_session_history",
                new_callable=AsyncMock,
            ) as get_session_history,
        ):
            history = await _get_resume_history(
                "active-session",
                config,
                max_messages=10,
            )

        self.assertEqual(history, [])
        get_session_history.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
