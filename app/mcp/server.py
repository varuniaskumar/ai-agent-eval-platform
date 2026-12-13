import os

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from app.tools.calculator_tool import calculator as safe_calculator
from app.tools.support_knowledge_tool import (
    support_knowledge_lookup as local_support_knowledge_lookup,
)


mcp = MCPServer(
    "AgentFlow Local Tools",
    instructions=(
        "Expose only local, read-only utilities: bounded arithmetic "
        "calculation and lookup of bundled AgentFlow support guidance."
    ),
)

_READ_ONLY_LOCAL_TOOL = ToolAnnotations(
    read_only_hint=True,
    open_world_hint=False,
)


@mcp.tool(annotations=_READ_ONLY_LOCAL_TOOL)
def calculator(expression: str) -> str:
    """Evaluate a bounded arithmetic expression without executing Python."""
    return str(safe_calculator.invoke({"expression": expression}))


@mcp.tool(annotations=_READ_ONLY_LOCAL_TOOL)
def support_knowledge_lookup(query: str) -> str:
    """Look up bundled AgentFlow setup and support guidance."""
    return str(local_support_knowledge_lookup.invoke({"query": query}))


def main() -> None:
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    if transport == "stdio":
        mcp.run()
    elif transport == "streamable-http":
        mcp.run(
            transport=transport,
            host=os.getenv("MCP_HOST", "127.0.0.1"),
            port=int(os.getenv("MCP_PORT", "8001")),
            streamable_http_path=os.getenv(
                "MCP_STREAMABLE_HTTP_PATH",
                "/mcp",
            ),
        )
    else:
        raise ValueError(
            "MCP_TRANSPORT must be 'stdio' or 'streamable-http'."
        )


if __name__ == "__main__":
    main()
