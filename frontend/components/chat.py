"""AI Chat interface with multi-document filtering, session history, and Source References panel."""

import uuid

import streamlit as st

from frontend.api_client import BackendAPIError, DocuIntelligenceClient
from frontend.components.sources import render_sources_panel


def render_chat(client: DocuIntelligenceClient) -> None:
    """Render conversational RAG Q&A alongside a live Source References panel."""
    st.title("AI Document Chat")
    st.caption(
        "Ask natural-language questions across one or multiple documents with page-level citations."
    )

    try:
        docs_payload = client.list_documents()
        current_settings = client.get_settings()
        sessions = client.list_chat_sessions()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    indexed_docs = [
        d for d in docs_payload.get("documents", []) if d.get("status") == "indexed"
    ]
    if not indexed_docs:
        st.info(
            "No indexed documents available yet. Upload a PDF, DOCX, or TXT file first."
        )
        return

    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = uuid.uuid4().hex
    if "latest_sources" not in st.session_state:
        st.session_state["latest_sources"] = []
    if "latest_citations" not in st.session_state:
        st.session_state["latest_citations"] = []

    # Controls bar: document scope, top_k, and session switcher
    ctrl1, ctrl2, ctrl3 = st.columns([3, 1, 2])
    doc_options = {f"{d['filename']} ({d['page_count']}p)": d["id"] for d in indexed_docs}
    selected_labels = ctrl1.multiselect(
        "Filter documents (leave empty to search all)",
        options=list(doc_options.keys()),
        default=[],
    )
    selected_doc_ids = [doc_options[lbl] for lbl in selected_labels] or None

    top_k = ctrl2.number_input(
        "Top K",
        min_value=1,
        max_value=20,
        value=int(current_settings.get("top_k", 5)),
    )

    with ctrl3:
        session_map = {
            f"{s['title'][:30]} ({s['id'][:6]})": s["id"] for s in sessions
        }
        new_col, load_col = st.columns([1, 2])
        if new_col.button("New Chat", use_container_width=True):
            st.session_state["chat_session_id"] = uuid.uuid4().hex
            st.session_state["latest_sources"] = []
            st.session_state["latest_citations"] = []
            st.rerun()

        if session_map:
            chosen_label = load_col.selectbox(
                "History",
                options=["Current Session"] + list(session_map.keys()),
                label_visibility="collapsed",
            )
            if chosen_label != "Current Session":
                chosen_id = session_map[chosen_label]
                if chosen_id != st.session_state["chat_session_id"]:
                    st.session_state["chat_session_id"] = chosen_id
                    st.rerun()

    active_session_id = st.session_state["chat_session_id"]
    history_messages: list[dict] = []
    if any(s["id"] == active_session_id for s in sessions):
        try:
            history_payload = client.get_chat_history(active_session_id)
            history_messages = history_payload.get("messages", [])
            # Populate latest sources from most recent assistant turn
            for msg in reversed(history_messages):
                if msg["role"] == "assistant" and msg.get("sources"):
                    st.session_state["latest_sources"] = msg["sources"]
                    break
        except BackendAPIError:
            history_messages = []

    chat_col, ref_col = st.columns([3, 2], gap="large")

    with chat_col:
        st.subheader("Conversation")
        if not history_messages:
            st.info(
                "Ask a question below to start a grounded conversation. "
                "Follow-up questions automatically preserve session context."
            )

        for msg in history_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        prompt = st.chat_input("Ask a question about your documents...")
        if prompt:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching documents and generating local answer..."):
                    try:
                        reply = client.ask_question(
                            question=prompt,
                            session_id=active_session_id,
                            document_ids=selected_doc_ids,
                            top_k=int(top_k),
                        )
                        st.markdown(reply["answer"])
                        if reply.get("insufficient_context"):
                            st.caption("Notice: The documents had insufficient evidence for a full answer.")
                        st.session_state["latest_sources"] = reply.get("sources", [])
                        st.session_state["latest_citations"] = reply.get("citations", [])
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))

    with ref_col:
        render_sources_panel(
            st.session_state.get("latest_sources", []),
            citations=st.session_state.get("latest_citations"),
            title="Source References Panel",
        )
