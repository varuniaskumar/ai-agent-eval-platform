from langgraph.graph import MessagesState


class AgentState(MessagesState, total=False):
    session_id: str
    question: str
    provider: str | None
    agent: str
    answer: str
    tool_iterations: int
    input_rejected: bool
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model_provider: str | None
    model_name: str | None
    fallback_used: bool