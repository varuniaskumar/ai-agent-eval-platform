# AgentFlow

AgentFlow is a Python 3.11 multi-agent application built with FastAPI,
LangGraph, LangChain, SQLAlchemy, Streamlit, MCP, Tavily, DeepEval, and
LangSmith-compatible tracing. It routes a request to one of four specialized
agents, executes allowlisted tools, preserves conversation state, exposes
SSE streaming, and optionally stores conversations and metrics in MySQL.

## Architecture

```text
Streamlit UI
    |
    | HTTP / SSE
    v
FastAPI
    |
    v
LangGraph StateGraph
    |-- input guardrail
    |-- structured intent classifier
    |-- technical / analysis / support / general agent
    |-- tool authorization and ToolNode
    |-- output guardrail
    |
    +--> Ollama / OpenAI / Gemini
    +--> Tavily web search
    +--> MCP calculator and support lookup
    +--> MySQL through SQLAlchemy
```

### Request flow

1. FastAPI validates the Pydantic request and runs an input guardrail.
2. LangGraph sends the message and bounded recent history to a structured
   router. The router returns `technical`, `analysis`, `support`, or `general`.
3. The selected agent receives a role-specific prompt and explicit tool set.
4. If the model requests a tool, LangGraph authorizes the tool name and runs
   it through `ToolNode`. Tool results become `ToolMessage` objects and the
   model is called again.
5. The final answer passes an output guardrail. FastAPI then stores the
   assistant message and execution metrics when MySQL is configured.

LangGraph `MessagesState` is the shared state. The `add_messages` reducer
appends messages. `InMemorySaver` provides checkpoints keyed by `session_id`,
which is passed as LangGraph's `thread_id`.

## Features implemented

- FastAPI chat, buffered/live SSE streaming, health, conversation, metrics,
  evaluation, and dashboard-support endpoints.
- Four specialized agents and structured LLM routing.
- LangChain tool calling with web search, calculator, and support lookup.
- Official MCP SDK server and LangChain MCP client.
- Conversation history limits and MySQL persistence.
- Ollama, OpenAI, and Gemini provider factories.
- Provider retries, jittered backoff, and consented cross-provider fallback.
- Input/output guardrails and per-agent tool authorization.
- DeepEval answer relevance and GEval-style answer quality evaluation.
- Optional LangSmith tracing through LangSmith/LangChain environment variables.
- Docker Compose for MySQL, migrations, MCP, backend, and Streamlit.

## Quick start

### Prerequisites

- Python 3.11
- MySQL 8.4.4 or Docker Desktop for MySQL and containers
- Ollama for the default local provider
- Optional API credentials for OpenAI, Gemini, Tavily, and DeepEval judges

### Local installation

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Start Ollama separately and pull the configured model:

```powershell
ollama serve
ollama pull llama3.2
```

Start the API:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Start the Streamlit frontend in another terminal:

```powershell
python -m streamlit run frontend/streamlit_app.py
```

Open `http://127.0.0.1:8501`. FastAPI documentation is at
`http://127.0.0.1:8000/docs`.

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | `ollama`, `openai`, or `gemini` | `ollama` |
| `LLM_REQUEST_TIMEOUT` | Provider timeout in seconds | `60` |
| `LLM_MAX_RETRIES` | Maximum retries after the initial attempt, 0-5 | `2` |
| `LLM_RETRY_BASE_DELAY` | Initial backoff delay | `0.5` |
| `LLM_RETRY_MAX_DELAY` | Maximum backoff delay | `8` |
| `LLM_FALLBACK_PROVIDER` | Optional fallback provider | unset |
| `LLM_ALLOW_CROSS_PROVIDER_FALLBACK` | Explicit consent for cross-provider fallback | `false` |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Local Ollama model | `llama3.2` |
| `OPENAI_API_KEY` | OpenAI credential | unset |
| `OPENAI_MODEL` | OpenAI model | `gpt-4o-mini` |
| `GOOGLE_API_KEY` | Gemini credential | unset |
| `GEMINI_MODEL` | Gemini model | `gemini-2.5-flash` |
| `TAVILY_API_KEY` | Tavily credential for web search | unset |
| `TAVILY_REQUEST_TIMEOUT` | Tavily timeout | `10` |
| `ENABLE_MCP` | Enable MCP startup and discovery | `false` |
| `MCP_REQUEST_TIMEOUT` | MCP discovery/tool timeout | `10` |
| `MCP_SERVER_URL` | Optional remote Streamable HTTP MCP URL | unset |
| `AGENTFLOW_MAX_HISTORY_TURNS` | Prior turns sent to a model, 0-... | `5` |
| `AGENTFLOW_MAX_TOOL_ITERATIONS` | Tool-call cycles per request, 0-10 | `4` |
| `DATABASE_URL` | Async MySQL URL using `mysql+asyncmy://` | unset |
| `AGENTFLOW_EVALUATION_PROVIDER` | `ollama`, `openai`, or `gemini` judge | `ollama` |
| `AGENTFLOW_EVALUATION_MODEL` | DeepEval judge model | provider default |
| `LANGSMITH_TRACING` | Enable LangSmith tracing | `false` |
| `LANGSMITH_API_KEY` | LangSmith credential | unset |
| `LANGSMITH_PROJECT` | LangSmith project name | `AgentFlow` |

Cloud credentials are secrets. Keep `.env` out of source control.

### Cross-provider fallback consent

A fallback differs from a retry. A retry repeats the request with the same
provider. Fallback sends the request and conversation context to another
configured provider. Set `LLM_ALLOW_CROSS_PROVIDER_FALLBACK=true` only when
that transfer is acceptable. The application does not silently transfer data
to another provider.

## API examples

### Chat

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/chat" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"session_id":"demo-session","message":"What is 25 percent of 80?","provider":"ollama"}'
```

### Stream chat

```powershell
curl.exe -N -H "Content-Type: application/json" `
  -d '{"session_id":"demo-session","message":"Explain Docker containers","provider":"ollama","buffered":false}' `
  http://127.0.0.1:8000/chat/stream
```

SSE events are `agent_selection`, `answer_chunk`, `metrics`, `completion`,
and `error`.

### Evaluate

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/evaluate" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"input":"What is 25 percent of 80?","actual_output":"20","expected_output":"20"}'
```

### Conversation and monitoring

- `GET /conversations/{session_id}?limit=50&offset=0`
- `GET /metrics?limit=50&offset=0`
- `GET /evaluations?limit=50&offset=0`

## Database setup

Set `DATABASE_URL` in `.env`, for example:

```text
DATABASE_URL=mysql+asyncmy://agentflow_user:password@127.0.0.1:3306/agentflow
```

Run migrations:

```powershell
alembic upgrade head
```

If `DATABASE_URL` is unset or contains a placeholder, repository operations
become no-ops for chat persistence instead of crashing the application.
LangGraph in-memory checkpoints remain active.

## MCP

The MCP server exposes only:

- `calculator`: bounded AST arithmetic, not Python `eval`
- `support_knowledge_lookup`: read-only bundled setup guidance

Run the MCP smoke test:

```powershell
python -m app.mcp.smoke_test
```

To enable FastAPI MCP integration:

```text
ENABLE_MCP=true
MCP_REQUEST_TIMEOUT=10
MCP_SERVER_URL=
```

Leaving `MCP_SERVER_URL` empty launches `python -m app.mcp.server` over stdio.
Set it to an HTTP MCP URL such as `http://localhost:8001/mcp` for a remote or
containerized server. MCP tools are independently allowlisted by agent:

| Agent | MCP tools |
|---|---|
| technical | calculator |
| analysis | calculator |
| support | support_knowledge_lookup |
| general | none |

## Docker

Set MySQL passwords and optional provider credentials in `.env`, then run:

```powershell
docker compose up --build
```

Services:

- MySQL: port internal to Compose
- Backend: `http://localhost:8000`
- Streamlit: `http://localhost:8501`
- MCP: internal `http://mcp:8001/mcp`

The migrate service runs `alembic upgrade head` before the backend starts.
On Windows, Docker uses `host.docker.internal` to reach host Ollama.

## Testing

Run the complete suite:

```powershell
python -m pytest -q
```

The suite uses mocks for provider SDKs and external services. It does not
require cloud credentials or live Tavily calls. Unit coverage includes routing,
provider factories, retries, guardrails, tools, MCP, memory, streaming,
database behavior, and DeepEval configuration. Integration coverage exercises
FastAPI routes with the graph or external operations mocked.

Run the MCP smoke test separately:

```powershell
python -m app.mcp.smoke_test
```

Run the live provider regression dataset:

```powershell
python -m app.evaluation.run_dataset
```

The dataset runner needs a working chat provider and a configured DeepEval
judge. The default judge is Ollama, so local Ollama credentials are not
needed, but Ollama must be running and the configured judge model must exist.

## Implementation decisions

- **LangGraph for orchestration:** a graph makes routing, tool cycles, and
  guardrails explicit. This is easier to reason about than hidden control flow
  in one large function.
- **Structured routing:** Pydantic `RouteDecision` requires the classifier to
  return a valid route. A deterministic keyword fallback keeps the application
  usable when structured model output fails.
- **Provider abstraction:** agents call one shared async LLM interface.
  Provider-specific SDKs live in the factory, so agent code remains portable.
- **Tool allowlists:** every agent has an explicit allowlist. LangGraph also
  rejects unauthorized tool calls before `ToolNode` executes them.
- **Safe tools:** the calculator uses a bounded AST. Tavily results are labeled
  untrusted and source URLs are validated. MCP tools are read-only.
- **Memory:** LangGraph checkpoints preserve session state. The model receives
  only a configured number of recent turns, which limits context cost.
- **Persistence:** SQLAlchemy is optional and MySQL is the durable store.
  Checkpoints are still in-memory and are lost on backend restart.
- **Streaming:** live SSE gives low time to first token but exposes drafts
  before output validation. Buffered mode waits for complete output validation.
- **Retries:** only recognized transient provider failures are retried.
  Permanent authentication and invalid-request failures fail fast. Jitter
  prevents synchronized retry bursts.
- **Fallback consent:** cross-provider fallback is opt-in because it changes
  the data boundary and cost.
- **Evaluation:** DeepEval is separate from chat latency, using answer
  relevancy and GEval answer-quality metrics. Metric failures are reported
  rather than silently converted to passing scores.

## Credential-free and credential-dependent status

| Feature | Status |
|---|---|
| Unit tests and mocks | Implemented and locally runnable |
| FastAPI routes and guardrails | Implemented; mocks cover integration behavior |
| LangGraph routing with mock provider | Implemented and unit tested |
| Ollama chat | Implemented; requires a running Ollama server/model |
| OpenAI chat | Implemented; requires `OPENAI_API_KEY` and billing/quota |
| Gemini chat | Implemented; requires `GOOGLE_API_KEY` and billing/quota |
| Tavily | Implemented; requires `TAVILY_API_KEY` |
| MCP stdio/server | Implemented and smoke tested in-process |
| Streamable HTTP MCP | Implemented; container/remote setup is environment-dependent |
| MySQL/SQLAlchemy | Implemented; live DB requires MySQL and migration |
| DeepEval + GEval | Implemented; live judge requires provider credentials/model |
| LangSmith | SDK/tracing variables supported; live tracing requires credentials |
| Docker Compose | Implemented; real containers require Docker and MySQL secrets |

## Known limitations

- No authentication or authorization is implemented for API endpoints.
- There is no CORS configuration. Deploy behind an explicit proxy or add a
  reviewed CORS policy before exposing the API publicly.
- LangGraph checkpoints are in-memory and are lost during backend restart.
- SQLAlchemy persistence is not tested against a live MySQL server in unit
  tests. Docker Compose migrations and MySQL behavior require a live database.
- Live SSE can expose answer text that is later replaced by output guardrails.
- Guardrails are heuristics and do not provide complete prompt-injection or
  secret-detection guarantees.
- Streamlit synchronously consumes the SSE HTTP stream; it is suitable for a
  demo, not a high-concurrency frontend.
- LangSmith tracing automatically depends on SDK configuration and is not
  active unless explicitly enabled. Traced prompts and outputs may contain
  sensitive data.
- Provider usage metadata and token counts vary by SDK/model.
- Tavily search quality and availability depend on its external service.
- MCP remote HTTP transport and Windows Application Control are
  environment-dependent.
- Evaluation thresholds are fixed at 0.7.
- The repository does not include a production secret manager or KMS.
