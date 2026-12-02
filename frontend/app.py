"""Main Streamlit entrypoint for DocuIntelligence."""

import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from frontend.api_client import BackendAPIError, DocuIntelligenceClient
from frontend.components.chat import render_chat
from frontend.components.dashboard import render_dashboard
from frontend.components.library import render_library
from frontend.components.settings import render_settings
from frontend.components.summaries import render_summaries
from frontend.components.upload import render_upload

st.set_page_config(
    page_title="DocuIntelligence — Private AI Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    backend_url = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
    client = DocuIntelligenceClient(base_url=backend_url)

    with st.sidebar:
        st.title("DocuIntelligence")
        st.caption("100% Local Private RAG Assistant")

        page = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "Upload Documents",
                "Document Library",
                "AI Chat & Sources",
                "Summaries & Compare",
                "Settings",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        try:
            health = client.get_health()
            if health.get("ollama_reachable") and health.get("llm_model_available"):
                st.success(f"Ollama Online · `{health.get('llm_model')}`")
            elif health.get("ollama_reachable"):
                st.warning(f"Ollama Online · Missing `{health.get('llm_model')}`")
            else:
                st.error("Ollama Offline")
        except BackendAPIError:
            st.error("Backend API Offline")

        st.caption("No data leaves your MacBook.")

    if page == "Dashboard":
        render_dashboard(client)
    elif page == "Upload Documents":
        render_upload(client)
    elif page == "Document Library":
        render_library(client)
    elif page == "AI Chat & Sources":
        render_chat(client)
    elif page == "Summaries & Compare":
        render_summaries(client)
    elif page == "Settings":
        render_settings(client)


if __name__ == "__main__":
    main()
