import re

from langchain_core.tools import tool


_ARTICLES = (
    {
        "title": "Starting the local AgentFlow services",
        "content": (
            "Start the API with `uvicorn app.main:app --reload`, then start "
            "the UI with `streamlit run frontend/streamlit_app.py`. The UI "
            "connects to the API at http://127.0.0.1:8000."
        ),
        "keywords": {
            "backend",
            "frontend",
            "streamlit",
            "server",
            "connect",
            "connection",
            "startup",
            "start",
            "api",
        },
    },
    {
        "title": "Connecting AgentFlow to local Ollama",
        "content": (
            "For local inference, set `LLM_PROVIDER=ollama` and "
            "`OLLAMA_BASE_URL=http://localhost:11434`, start the Ollama "
            "service, and make sure the model named by `OLLAMA_MODEL` is "
            "available locally."
        ),
        "keywords": {
            "ollama",
            "local",
            "model",
            "timeout",
            "connection",
            "provider",
            "unavailable",
        },
    },
    {
        "title": "Configuring cloud provider credentials",
        "content": (
            "OpenAI requires `OPENAI_API_KEY` and `OPENAI_MODEL`. Gemini "
            "requires `GOOGLE_API_KEY` and `GEMINI_MODEL`. Configure these "
            "values in a local `.env` file or process environment; never "
            "commit credentials or paste them into support requests."
        ),
        "keywords": {
            "openai",
            "gemini",
            "credential",
            "credentials",
            "key",
            "api",
            "billing",
            "provider",
            "secret",
            "authentication",
        },
    },
    {
        "title": "Conversation sessions and memory",
        "content": (
            "Each chat request needs a unique `session_id`. AgentFlow uses it "
            "as the LangGraph thread ID. Checkpoints are held in memory and "
            "are lost when the backend restarts."
        ),
        "keywords": {
            "session",
            "memory",
            "history",
            "conversation",
            "thread",
            "restart",
            "lost",
            "chat",
        },
    },
)


@tool("support_knowledge_lookup")
def support_knowledge_lookup(query: str) -> str:
    """Look up local AgentFlow setup and support guidance."""
    terms = set(re.findall(r"[a-z0-9]+", query.casefold()))
    if not terms:
        return "No matching local support articles were found."

    matches = [
        (len(terms & article["keywords"]), article)
        for article in _ARTICLES
    ]
    best_matches = sorted(
        (match for match in matches if match[0] > 0),
        key=lambda match: match[0],
        reverse=True,
    )[:3]
    if not best_matches:
        return "No matching local support articles were found."

    return "\n\n".join(
        f"{article['title']}\n{article['content']}"
        for _, article in best_matches
    )
