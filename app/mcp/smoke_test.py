import asyncio

from mcp import Client
from mcp.types import TextContent

from app.mcp.server import mcp


async def main() -> None:
    async with Client(mcp, raise_exceptions=True) as client:
        discovered = await client.list_tools()
        names = {tool.name for tool in discovered.tools}
        expected = {"calculator", "support_knowledge_lookup"}
        if names != expected:
            raise AssertionError(
                f"Expected exactly {sorted(expected)}; discovered {sorted(names)}."
            )

        calculation = await client.call_tool(
            "calculator",
            {"expression": "6 * 7"},
        )
        if calculation.is_error:
            raise AssertionError("MCP calculator reported an error.")
        calculation_text = "\n".join(
            block.text
            for block in calculation.content
            if isinstance(block, TextContent)
        )
        if "42" not in calculation_text:
            raise AssertionError("MCP calculator returned an unexpected result.")

        support = await client.call_tool(
            "support_knowledge_lookup",
            {"query": "How do I connect to Ollama locally?"},
        )
        if support.is_error:
            raise AssertionError("MCP support lookup reported an error.")
        support_text = "\n".join(
            block.text
            for block in support.content
            if isinstance(block, TextContent)
        )
        if "OLLAMA_BASE_URL" not in support_text:
            raise AssertionError("MCP support lookup returned unexpected guidance.")

    print("MCP server smoke test passed: calculator and support lookup.")


if __name__ == "__main__":
    asyncio.run(main())
