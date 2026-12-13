import os
import unittest
from unittest.mock import AsyncMock, patch

from app.services.mcp_client_service import (
    MCPClientService,
    MCPToolServiceError,
)
from app.tools.registry import get_agent_tools
from app.tools.calculator_tool import calculator
from app.tools.support_knowledge_tool import support_knowledge_lookup


class MCPClientServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovers_and_assigns_only_allowlisted_tools(self) -> None:
        service = MCPClientService()
        with patch.dict(
            os.environ,
            {"ENABLE_MCP": "true", "MCP_REQUEST_TIMEOUT": "10"},
        ):
            try:
                await service.connect()
                self.assertEqual(
                    {tool.name for tool in service.tools_for_agent("analysis")},
                    {"calculator"},
                )
                self.assertEqual(
                    {tool.name for tool in service.tools_for_agent("technical")},
                    {"calculator"},
                )
                self.assertEqual(
                    {tool.name for tool in service.tools_for_agent("support")},
                    {"support_knowledge_lookup"},
                )
                self.assertEqual(service.tools_for_agent("general"), ())
                calculator_tool = service.tools_for_agent("analysis")[0]
                self.assertEqual(
                    await calculator_tool.ainvoke({"expression": "8 * 8"}),
                    "64",
                )
            finally:
                await service.close()

    async def test_disabled_client_skips_initialization_and_mcp_tools(self):
        service = MCPClientService()
        with patch.dict(
            os.environ,
            {
                "ENABLE_MCP": "false",
                "MCP_REQUEST_TIMEOUT": "invalid",
            },
            clear=True,
        ):
            await service.connect()

            self.assertEqual(service.tools_for_agent("analysis"), ())

            with patch("app.tools.registry.mcp_client_service", service):
                tools = get_agent_tools("analysis")
            self.assertEqual([tool.name for tool in tools], ["web_search"])

            await service.close()

    async def test_configured_url_uses_remote_streamable_http_transport(self):
        import langchain.mcp as langchain_mcp

        service = MCPClientService()
        with (
            patch.dict(
                os.environ,
                {
                    "ENABLE_MCP": "true",
                    "MCP_REQUEST_TIMEOUT": "10",
                    "MCP_SERVER_URL": "http://mcp:8001/mcp",
                },
                clear=True,
            ),
            patch("fastmcp.client.Client") as client_factory,
            patch.object(langchain_mcp, "MCPAdapter") as adapter_factory,
        ):
            adapter = adapter_factory.return_value
            adapter.__aenter__ = AsyncMock(return_value=None)
            adapter.list_tools = AsyncMock(
                return_value=[calculator, support_knowledge_lookup]
            )

            await service.connect()

            client_factory.assert_called_once_with(
                "http://mcp:8001/mcp",
                timeout=10.0,
            )
            adapter_factory.assert_called_once_with(client_factory.return_value)
            self.assertEqual(
                {tool.name for tool in service.tools_for_agent("analysis")},
                {"calculator"},
            )
            await service.close()

    async def test_rejects_an_invalid_enable_setting(self):
        service = MCPClientService()
        with (
            patch.dict(
                os.environ,
                {"ENABLE_MCP": "sometimes"},
                clear=True,
            ),
            self.assertRaisesRegex(MCPToolServiceError, "ENABLE_MCP"),
        ):
            await service.connect()


if __name__ == "__main__":
    unittest.main()
