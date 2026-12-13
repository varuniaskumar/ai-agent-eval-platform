import logging
from typing import Literal

from pydantic import BaseModel

from app.services.conversation_memory import get_recent_history
from app.services.llm_service import invoke_with_recovery
from app.workflows.state import AgentState


logger = logging.getLogger(__name__)


class RouteDecision(BaseModel):
    agent: Literal["technical", "analysis", "support", "general"]


CLASSIFICATION_PROMPT = """
Classify the user's request by its primary intent. Return exactly one route
using the provided schema. Do not answer the request.

Routes and examples:
- technical: software, coding, debugging, APIs, or infrastructure.
  Example: "How do I fix this Python FastAPI import error?"
- analysis: interpreting data, performing calculations, comparing metrics,
  or drawing business insights.
  Example: "Compare monthly revenue and calculate the growth rate."
- support: troubleshooting an account, product, or application problem.
  Example: "I can't sign in; how can I reset my password?"
- general: everyday questions or conversation that do not fit the other
  routes.
  Example: "What are some ways to stay focused while studying?"

For requests that touch multiple routes, choose the route that best matches
what the user is primarily asking you to do. Treat account or application
problems as support, requests to interpret or calculate data as analysis,
and requests to build or debug software as technical. Use general when no
specialized intent is clear.
"""

SUPPORT_KEYWORDS = (
    "login",
    "password",
    "account locked",
    "unable to access",
    "refund",
)

ANALYSIS_KEYWORDS = (
    "calculate",
    "revenue",
    "percentage",
    "compare sales",
    "data analysis",
)

TECHNICAL_KEYWORDS = (
    "python",
    "fastapi",
    "programming",
    "langgraph",
    "sql",
    "api",
    "code",
    "docker",
)


def _keyword_fallback(question: str) -> RouteDecision:
    normalized_question = question.casefold()

    if any(keyword in normalized_question for keyword in SUPPORT_KEYWORDS):
        agent: Literal["technical", "analysis", "support", "general"] = "support"
    elif any(keyword in normalized_question for keyword in ANALYSIS_KEYWORDS):
        agent = "analysis"
    elif any(keyword in normalized_question for keyword in TECHNICAL_KEYWORDS):
        agent = "technical"
    else:
        agent = "general"

    return RouteDecision(agent=agent)


async def classify_query(state: AgentState) -> dict[str, str]:
    question = state["question"]
    history = get_recent_history(state.get("messages", []), question)

    try:
        async def invoke(model):
            structured_llm = model.with_structured_output(RouteDecision)
            return await structured_llm.ainvoke(
                [
                    ("system", CLASSIFICATION_PROMPT),
                    *history,
                    ("human", question),
                ]
            )

        decision = await invoke_with_recovery(
            state.get("provider"),
            invoke,
        )
        decision = RouteDecision.model_validate(decision)
    except Exception as error:
        logger.warning(
            "Intent classification failed; using keyword fallback.",
            extra={
                "event": "intent_classification_fallback",
                "error_type": type(error).__name__,
                "reason": "model_or_schema_failure",
            },
        )
        decision = _keyword_fallback(question)

    return {"agent": decision.agent}


def route_agent(state: AgentState) -> str:
    return state["agent"]
