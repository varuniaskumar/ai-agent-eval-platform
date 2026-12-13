from langchain_core.tools import BaseTool

from app.services.mcp_client_service import mcp_client_service
from app.tools.web_search_tool import web_search


_BASE_TOOLS_BY_AGENT: dict[str, tuple[BaseTool, ...]] = {
    "technical": (web_search,),
    "analysis": (web_search,),
    "support": (web_search,),
    "general": (web_search,),
}


def get_agent_tools(agent_name: str) -> tuple[BaseTool, ...]:
    try:
        base_tools = _BASE_TOOLS_BY_AGENT[agent_name]
    except KeyError as error:
        raise ValueError(f"Unknown AgentFlow agent: {agent_name}.") from error
    return (*base_tools, *mcp_client_service.tools_for_agent(agent_name))
