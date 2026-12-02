"""Application Settings page for tuning local LLM, chunking, and retrieval."""

import streamlit as st

from frontend.api_client import BackendAPIError, DocuIntelligenceClient


def render_settings(client: DocuIntelligenceClient) -> None:
    """Render runtime configuration controls persisted in local SQLite."""
    st.title("Application Settings")
    st.caption(
        "Tune local Ollama inference, Apple Silicon memory footprint, chunking, and retrieval limits."
    )

    try:
        cfg = client.get_settings()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    available_models = cfg.get("available_models", [])
    current_llm = cfg.get("llm_model", "qwen3.5:4b")

    with st.form("app_settings_form"):
        st.subheader("Local Model Configuration")
        if available_models:
            if current_llm not in available_models:
                model_choices = [current_llm] + available_models
            else:
                model_choices = available_models
            llm_model = st.selectbox(
                "Active Ollama LLM Model",
                options=model_choices,
                index=model_choices.index(current_llm),
            )
        else:
            llm_model = st.text_input("Active Ollama LLM Model", value=current_llm)

        st.text_input(
            "Embedding Model (configured via .env)",
            value=cfg.get("embed_model", "nomic-embed-text"),
            disabled=True,
        )

        m1, m2 = st.columns(2)
        temperature = m1.slider(
            "Temperature (lower = more factual)",
            min_value=0.0,
            max_value=1.0,
            value=float(cfg.get("temperature", 0.1)),
            step=0.05,
        )
        num_ctx = m2.select_slider(
            "Context Window (tokens, keep 4096-8192 for 16 GB MacBook)",
            options=[2048, 4096, 8192, 16384],
            value=int(cfg.get("num_ctx", 4096))
            if int(cfg.get("num_ctx", 4096)) in {2048, 4096, 8192, 16384}
            else 4096,
        )

        st.divider()
        st.subheader("Chunking & Retrieval Defaults")
        c1, c2, c3 = st.columns(3)
        chunk_size = c1.number_input(
            "Default Chunk Size",
            min_value=200,
            max_value=4000,
            value=int(cfg.get("chunk_size", 1000)),
            step=100,
        )
        chunk_overlap = c2.number_input(
            "Default Chunk Overlap",
            min_value=0,
            max_value=1000,
            value=int(cfg.get("chunk_overlap", 200)),
            step=50,
        )
        top_k = c3.number_input(
            "Default Top-K Passages",
            min_value=1,
            max_value=20,
            value=int(cfg.get("top_k", 5)),
        )

        saved = st.form_submit_button("Save Settings", type="primary")
        if saved:
            if int(chunk_overlap) >= int(chunk_size):
                st.error("Chunk overlap must be strictly less than chunk size.")
            else:
                try:
                    client.update_settings(
                        {
                            "llm_model": llm_model,
                            "temperature": float(temperature),
                            "num_ctx": int(num_ctx),
                            "chunk_size": int(chunk_size),
                            "chunk_overlap": int(chunk_overlap),
                            "top_k": int(top_k),
                        }
                    )
                    st.success("Settings saved and persisted locally.")
                except BackendAPIError as exc:
                    st.error(str(exc))

    st.divider()
    st.subheader("System Constraints")
    st.write(
        f"- **Max Upload Size:** {cfg.get('max_upload_size_mb')} MB\n"
        f"- **Allowed Extensions:** {', '.join(cfg.get('allowed_extensions', []))}\n"
        "- **Privacy Mode:** 100% local inference (external AI APIs blocked)"
    )
