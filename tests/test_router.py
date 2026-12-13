import unittest
from unittest.mock import AsyncMock, Mock, patch

from app.workflows.router import (
    RouteDecision,
    classify_query,
    route_agent,
)


class ClassifyQueryTests(unittest.IsolatedAsyncioTestCase):
    def _invoke_model(self, llm):
        async def invoke(_provider, callback):
            return await callback(llm)

        return patch(
            "app.workflows.router.invoke_with_recovery",
            side_effect=invoke,
        )

    async def test_classifies_each_supported_route(self) -> None:
        cases = (
            ("How do I fix a Python import error?", "technical"),
            ("Compare revenue and calculate the growth rate.", "analysis"),
            ("I cannot log in to my account.", "support"),
            ("What are some good weekend activities?", "general"),
        )

        for question, expected_agent in cases:
            with self.subTest(expected_agent=expected_agent):
                llm = Mock()
                structured_llm = Mock()
                structured_llm.ainvoke = AsyncMock(
                    return_value=RouteDecision(agent=expected_agent)
                )
                llm.with_structured_output.return_value = structured_llm

                with self._invoke_model(llm):
                    result = await classify_query({"question": question})

                self.assertEqual(result, {"agent": expected_agent})
                llm.with_structured_output.assert_called_once_with(RouteDecision)
                structured_llm.ainvoke.assert_awaited_once()

    async def test_ambiguous_request_uses_structured_primary_intent(self) -> None:
        question = "I cannot log in, and I also need to compare monthly revenue."
        llm = Mock()
        structured_llm = Mock()
        structured_llm.ainvoke = AsyncMock(
            return_value=RouteDecision(agent="analysis")
        )
        llm.with_structured_output.return_value = structured_llm

        with self._invoke_model(llm):
            result = await classify_query({"question": question})

        self.assertEqual(result, {"agent": "analysis"})
        messages = structured_llm.ainvoke.await_args.args[0]
        self.assertIn("primary intent", messages[0][1])
        self.assertEqual(messages[1], ("human", question))

    async def test_invalid_structured_outputs_use_keyword_fallback(self) -> None:
        for invalid_output in (
            {"agent": "unknown"},
            {"category": "support"},
            "support",
        ):
            with self.subTest(invalid_output=invalid_output):
                llm = Mock()
                structured_llm = Mock()
                structured_llm.ainvoke = AsyncMock(return_value=invalid_output)
                llm.with_structured_output.return_value = structured_llm

                with (
                    self._invoke_model(llm),
                    self.assertLogs("app.workflows.router", level="WARNING"),
                ):
                    result = await classify_query(
                        {"question": "I cannot login to my account"}
                    )

                self.assertEqual(result, {"agent": "support"})

    async def test_llm_failure_uses_keyword_fallback_for_ambiguous_request(self) -> None:
        llm = Mock()
        structured_llm = Mock()
        structured_llm.ainvoke = AsyncMock(
            side_effect=RuntimeError("model unavailable")
        )
        llm.with_structured_output.return_value = structured_llm

        with (
            patch(
                "app.workflows.router.invoke_with_recovery",
                side_effect=RuntimeError("model unavailable"),
            ),
            self.assertLogs("app.workflows.router", level="WARNING"),
        ):
            result = await classify_query(
                {"question": "I cannot login; please compare the revenue."}
            )

        self.assertEqual(result, {"agent": "support"})

    async def test_unsupported_structured_output_uses_keyword_fallback(self) -> None:
        llm = Mock()
        llm.with_structured_output.side_effect = NotImplementedError(
            "structured output is unavailable"
        )

        with (
            self._invoke_model(llm),
            self.assertLogs("app.workflows.router", level="WARNING"),
        ):
            result = await classify_query({"question": "Help me debug this Python code"})

        self.assertEqual(result, {"agent": "technical"})

    def test_route_agent_reads_existing_state_key(self) -> None:
        self.assertEqual(route_agent({"agent": "analysis"}), "analysis")


if __name__ == "__main__":
    unittest.main()
