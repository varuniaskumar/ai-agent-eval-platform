from __future__ import annotations

import asyncio
import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from langchain_core.tools import BaseTool

if TYPE_CHECKING:
    from langchain.mcp import MCPAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MCP_REQUEST_TIMEOUT = 10.0
MCP_TOOL_AGENT_ALLOWLIST = {
    "calculator": frozenset({"analysis", "technical"}),
    "support_knowledge_lookup": frozenset({"support"}),
}


class MCPToolServiceError(RuntimeError):
    """Raised when the local MCP server cannot provide its allowed tools."""


def _is_mcp_enabled() -> bool:
    value = os.getenv("ENABLE_MCP", "false").strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise MCPToolServiceError(
        "ENABLE_MCP must be a boolean value: true/false, 1/0, yes/no, or on/off."
    )


def _get_request_timeout() -> float:
    value = os.getenv("MCP_REQUEST_TIMEOUT", str(DEFAULT_MCP_REQUEST_TIMEOUT))
    try:
        timeout = float(value)
    except ValueError as error:
        raise MCPToolServiceError(
            "MCP_REQUEST_TIMEOUT must be a positive number of seconds."
        ) from error

    if not math.isfinite(timeout) or timeout <= 0:
        raise MCPToolServiceError(
            "MCP_REQUEST_TIMEOUT must be a positive number of seconds."
        )
    return timeout


class MCPClientService:
    def __init__(self) -> None:
        self._enabled: bool | None = None
        self._adapter: MCPAdapter | None = None
        self._tools: dict[str, BaseTool] = {}

    async def connect(self) -> None:
        if self._enabled is None:
            self._enabled = _is_mcp_enabled()
        if not self._enabled:
            return
        if self._adapter is not None:
            return

        try:
            from fastmcp.client import Client as FastMCPClient
            from fastmcp.client.transports import StdioTransport
            from langchain.mcp import MCPAdapter
        except ImportError as error:
            raise MCPToolServiceError(
                "MCP is enabled, but its client dependencies could not be "
                "imported. Confirm they are installed and approved by "
                "Windows Application Control. If cryptography._rust is "
                "blocked, ask your administrator to review or approve the "
                "native dependency, or set ENABLE_MCP=false to start without "
                "MCP."
            ) from error

        request_timeout = _get_request_timeout()
        server_url = os.getenv("MCP_SERVER_URL", "").strip()
        if server_url:
            parsed_url = urlparse(server_url)
            if (
                parsed_url.scheme not in {"http", "https"}
                or not parsed_url.netloc
            ):
                raise MCPToolServiceError(
                    "MCP_SERVER_URL must be a valid HTTP or HTTPS URL."
                )
            transport = server_url
        else:
            transport = StdioTransport(
                command=sys.executable,
                args=["-m", "app.mcp.server"],
                cwd=str(PROJECT_ROOT),
                keep_alive=True,
            )
        client = FastMCPClient(transport, timeout=request_timeout)
        adapter = MCPAdapter(client)
        entered = False

        try:
            await asyncio.wait_for(
                adapter.__aenter__(),
                timeout=request_timeout,
            )
            entered = True
            discovered_tools = await asyncio.wait_for(
                adapter.list_tools(),
                timeout=request_timeout,
            )
            tools = {
                tool.name: tool
                for tool in discovered_tools
                if tool.name in MCP_TOOL_AGENT_ALLOWLIST
            }
            for tool in tools.values():
                original_coroutine = getattr(tool, "coroutine", None)
                if original_coroutine is not None:
                    async def normalized_coroutine(
                        _original=original_coroutine,
                        **arguments,
                    ):
                        result = await _original(**arguments)
                        content = result[0] if isinstance(result, tuple) else result
                        if isinstance(content, list):
                            text = [
                                block.get("text", "")
                                if isinstance(block, dict)
                                else getattr(block, "text", "")
                                for block in content
                            ]
                            return "\n".join(value for value in text if value)
                        return str(content)

                    tool.coroutine = normalized_coroutine
                    tool.response_format = "content"
            missing_tools = set(MCP_TOOL_AGENT_ALLOWLIST) - set(tools)
            if missing_tools:
                missing = ", ".join(sorted(missing_tools))
                raise MCPToolServiceError(
                    f"The MCP server did not advertise required tools: {missing}."
                )
        except TimeoutError:
            if entered:
                await adapter.__aexit__(None, None, None)
            raise MCPToolServiceError(
                "Timed out connecting to or discovering tools from the local MCP server."
            ) from None
        except BaseException as error:
            if entered:
                await adapter.__aexit__(
                    type(error),
                    error,
                    error.__traceback__,
                )
            raise

        self._adapter = adapter
        self._tools = tools

    async def close(self) -> None:
        adapter = self._adapter
        self._adapter = None
        self._tools = {}
        if adapter is not None:
            await adapter.__aexit__(None, None, None)

    def tools_for_agent(self, agent_name: str) -> tuple[BaseTool, ...]:
        if agent_name not in {"analysis", "technical", "support", "general"}:
            raise ValueError(f"Unknown AgentFlow agent: {agent_name}.")

        if self._enabled is None:
            self._enabled = _is_mcp_enabled()
        if not self._enabled:
            return ()

        allowed_tool_names = {
            tool_name
            for tool_name, agents in MCP_TOOL_AGENT_ALLOWLIST.items()
            if agent_name in agents
        }
        if not allowed_tool_names:
            return ()
        if self._adapter is None:
            raise MCPToolServiceError(
                "The local MCP client has not connected to its server."
            )
        return tuple(
            self._tools[tool_name]
            for tool_name in sorted(allowed_tool_names)
        )


mcp_client_service = MCPClientService()
