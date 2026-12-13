from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="AgentFlow AI",
    page_icon=":material/hub:",
    layout="wide",
)

chat_page = st.Page(
    str(PROJECT_ROOT / "app_pages" / "chat.py"),
    title="Chat",
    icon=":material/chat:",
    url_path="chat",
    help="Talk with AgentFlow and switch between available LLM providers.",
)
dashboard_page = st.Page(
    str(PROJECT_ROOT / "frontend" / "dashboard.py"),
    title="Monitoring Dashboard",
    icon=":material/monitoring:",
    url_path="dashboard",
    help="Review real execution, latency, evaluation, usage, and API cost metrics.",
)

page = st.navigation(
    [chat_page, dashboard_page],
    position="top",
)
st.title(page.title, icon=page.icon)
page.run()