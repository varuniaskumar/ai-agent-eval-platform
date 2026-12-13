import os
from uuid import uuid4

import httpx
import streamlit as st
from dotenv import load_dotenv

from frontend.chat_stream import iter_sse_events

load_dotenv()

PROVIDERS = ("ollama", "openai", "gemini")

st.caption("Multi-agent intelligence platform")

configured_provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
if configured_provider not in PROVIDERS:
    st.error("LLM_PROVIDER must be ollama, openai, or gemini.")
    configured_provider = "ollama"

provider = st.selectbox(
    "LLM provider",
    options=PROVIDERS,
    index=PROVIDERS.index(configured_provider),
)

api_url = os.getenv("AGENTFLOW_API_URL", "http://127.0.0.1:8000").rstrip("/")

if st.button("New chat", icon=":material/add:", type="secondary"):
    st.session_state.session_id = str(uuid4())
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("incomplete"):
            st.caption("Incomplete response; it was not saved as a completed answer.")

buffered = st.checkbox(
    "Validate the full response before displaying it",
    help=(
        "Buffered mode waits for the selected agent to finish and pass output "
        "checks before showing any answer text."
    ),
)
question = st.chat_input("Ask AgentFlow anything")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        status_placeholder = st.empty()
        partial_answer = ""
        final_answer = None
        completion_status = None
        selected_agent = None
        metrics = {}
        stream_error = None
        try:
            with httpx.stream(
                "POST",
                f"{api_url}/chat/stream",
                json={
                    "session_id": st.session_state.session_id,
                    "message": question,
                    "provider": provider,
                    "buffered": buffered,
                },
                timeout=httpx.Timeout(180.0, connect=10.0),
            ) as response:
                response.raise_for_status()
                for event, data in iter_sse_events(response.iter_lines()):
                    if event == "agent_selection":
                        selected_agent = data.get("agent")
                        if isinstance(selected_agent, str):
                            status_placeholder.caption(
                                f"Selected agent: {selected_agent}"
                            )
                    elif event == "answer_chunk":
                        text = data.get("text")
                        if isinstance(text, str):
                            partial_answer += text
                            answer_placeholder.markdown(partial_answer)
                    elif event == "metrics":
                        metrics = data
                    elif event == "completion":
                        completion_status = data.get("status")
                        answer = data.get("answer")
                        if isinstance(answer, str):
                            final_answer = answer
                    elif event == "error":
                        message = data.get("message")
                        stream_error = (
                            message
                            if isinstance(message, str)
                            else "Unable to complete this response."
                        )

            if completion_status in {"completed", "rejected"} and final_answer is not None:
                answer_placeholder.markdown(final_answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": final_answer}
                )
                details = []
                agent = selected_agent or metrics.get("agent")
                if isinstance(agent, str):
                    details.append(f"Agent: {agent}")
                if metrics.get("provider") and metrics.get("model"):
                    details.append(
                        f"Model: {metrics['provider']}/{metrics['model']}"
                    )
                if metrics.get("fallback_used"):
                    details.append("Cross-provider fallback used")
                ttft = metrics.get("time_to_first_token_ms")
                if isinstance(ttft, (float, int)):
                    details.append(f"Time to first token: {ttft:.0f} ms")
                latency = metrics.get("total_latency_ms")
                if isinstance(latency, (float, int)):
                    details.append(f"Total latency: {latency:.0f} ms")
                tokens = metrics.get("total_tokens")
                if isinstance(tokens, int):
                    details.append(f"Tokens: {tokens}")
                if details:
                    status_placeholder.caption(" | ".join(details))
            else:
                if partial_answer:
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": partial_answer,
                            "incomplete": True,
                        }
                    )
                st.error(
                    stream_error
                    or "The response ended before completion; partial output was not saved."
                )
        except httpx.HTTPStatusError as error:
            try:
                detail = error.response.json().get("detail")
            except ValueError:
                detail = None
            st.error(detail or f"Backend request failed ({error.response.status_code}).")
        except httpx.TimeoutException:
            if partial_answer:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": partial_answer,
                        "incomplete": True,
                    }
                )
            st.error("The response stream timed out; partial output was not saved.")
        except httpx.RequestError:
            if partial_answer:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": partial_answer,
                        "incomplete": True,
                    }
                )
            st.error("Unable to connect to the backend.")
        except ValueError:
            if partial_answer:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": partial_answer,
                        "incomplete": True,
                    }
                )
            st.error("The backend returned an invalid response stream.")
