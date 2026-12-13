import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage

from app.evaluation.deepeval_service import evaluate_answer
from app.services.mcp_client_service import mcp_client_service
from app.tools.config import get_max_tool_iterations
from app.workflows.graph import agent_graph


_SUPPORTED_AGENTS = {"technical", "analysis", "support", "general"}


def load_dataset() -> list[dict[str, str]]:
    dataset_path = Path(__file__).with_name("dataset.json")
    raw_cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cases, list):
        raise ValueError("The evaluation dataset must be a JSON list.")

    cases: list[dict[str, str]] = []
    for index, case in enumerate(raw_cases):
        if not isinstance(case, dict):
            raise ValueError(f"Dataset entry {index} must be an object.")
        agent = case.get("agent")
        input_text = case.get("input")
        expected_output = case.get("expected_output")
        if (
            not isinstance(agent, str)
            or agent not in _SUPPORTED_AGENTS
            or not isinstance(input_text, str)
            or not input_text.strip()
            or not isinstance(expected_output, str)
            or not expected_output.strip()
        ):
            raise ValueError(f"Dataset entry {index} is missing valid fields.")
        cases.append(
            {
                "agent": agent,
                "input": input_text,
                "expected_output": expected_output,
            }
        )
    return cases


async def run_dataset() -> list[dict[str, Any]]:
    cases = load_dataset()
    max_tool_iterations = get_max_tool_iterations()
    await mcp_client_service.connect()
    try:
        results: list[dict[str, Any]] = []
        for case in cases:
            question = case["input"]
            session_id = f"deepeval-regression-{uuid4()}"
            graph_result = await agent_graph.ainvoke(
                {
                    "session_id": session_id,
                    "question": question,
                    "messages": [HumanMessage(content=question)],
                    "tool_iterations": 0,
                },
                config={
                    "configurable": {"thread_id": session_id},
                    "recursion_limit": max_tool_iterations * 2 + 10,
                },
            )
            evaluation = await evaluate_answer(
                input=question,
                actual_output=graph_result["answer"],
                expected_output=case["expected_output"],
            )
            results.append(
                {
                    "expected_agent": case["agent"],
                    "actual_agent": graph_result["agent"],
                    "agent_match": graph_result["agent"] == case["agent"],
                    "evaluation": evaluation.model_dump(mode="json"),
                }
            )
        return results
    finally:
        await mcp_client_service.close()


async def _main() -> None:
    print(json.dumps(await run_dataset(), indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
