import os
import unittest
from unittest.mock import patch

from mcp import Client
from mcp.types import TextContent

from app.mcp.server import main, mcp


class MCPServerTests(unittest.IsolatedAsyncioTestCase):
    def test_streamable_http_transport_uses_container_listen_settings(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "MCP_TRANSPORT": "streamable-http",
                    "MCP_HOST": "0.0.0.0",
                    "MCP_PORT": "8001",
                    "MCP_STREAMABLE_HTTP_PATH": "/mcp",
                },
                clear=True,
            ),
            patch("app.mcp.server.mcp.run") as run,
        ):
            main()

        run.assert_called_once_with(
            transport="streamable-http",
            host="0.0.0.0",
            port=8001,
            streamable_http_path="/mcp",
        )

    async def test_server_exposes_only_the_read_only_tools(self) -> None:
        async with Client(mcp, raise_exceptions=True) as client:
            discovered = await client.list_tools()

        self.assertEqual(
            {tool.name for tool in discovered.tools},
            {"calculator", "support_knowledge_lookup"},
        )
        self.assertTrue(
            all(
                tool.annotations is not None
                and tool.annotations.read_only_hint
                for tool in discovered.tools
            )
        )

    async def test_calculator_and_support_lookup_work_over_mcp(self) -> None:
        async with Client(mcp, raise_exceptions=True) as client:
            calculation = await client.call_tool(
                "calculator",
                {"expression": "6 * 7"},
            )
            support = await client.call_tool(
                "support_knowledge_lookup",
                {"query": "How do I connect to Ollama locally?"},
            )

        self.assertFalse(calculation.is_error)
        calculation_text = self._text_content(calculation.content)
        self.assertIn("42", calculation_text)
        self.assertFalse(support.is_error)
        self.assertIn("OLLAMA_BASE_URL", self._text_content(support.content))

    async def test_calculator_errors_are_reported_as_tool_errors(self) -> None:
        async with Client(mcp, raise_exceptions=True) as client:
            result = await client.call_tool(
                "calculator",
                {"expression": "1 / 0"},
            )

        self.assertTrue(result.is_error)

    @staticmethod
    def _text_content(content) -> str:
        return "\n".join(
            block.text
            for block in content
            if isinstance(block, TextContent)
        )


if __name__ == "__main__":
    unittest.main()
