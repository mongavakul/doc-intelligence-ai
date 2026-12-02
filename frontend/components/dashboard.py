"""Dashboard view showing system readiness, KPIs, and quick semantic search."""

import streamlit as st

from frontend.api_client import BackendAPIError, DocuIntelligenceClient
from frontend.components.sources import render_sources_panel


def render_dashboard(client: DocuIntelligenceClient) -> None:
    """Render the executive overview dashboard."""
    st.title("DocuIntelligence Dashboard")
    st.caption(
        "Private, 100% local AI document intelligence powered by Ollama, ChromaDB, and FastAPI."
    )

    try:
        health = client.get_health()
        docs_payload = client.list_documents()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    documents = docs_payload.get("documents", [])
    indexed_docs = [d for d in documents if d.get("status") == "indexed"]
    total_pages = sum(int(d.get("page_count", 0)) for d in documents)
    total_chunks = sum(int(d.get("chunk_count", 0)) for d in documents)
    total_kb = sum(int(d.get("file_size", 0)) for d in documents) / 1024.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents", len(documents), f"{len(indexed_docs)} indexed")
    col2.metric("Total Pages", total_pages)
    col3.metric("Indexed Chunks", total_chunks)
    col4.metric("Library Size", f"{total_kb:.1f} KB")

    st.divider()
    st.subheader("Local AI Stack Readiness")
    s1, s2, s3 = st.columns(3)
    with s1:
        if health.get("database_ok") and health.get("vector_store_ok"):
            st.success("Storage Ready (SQLite + ChromaDB)")
        else:
            st.error("Storage Degraded")
    with s2:
        llm_name = health.get("llm_model", "qwen3.5:4b")
        if health.get("ollama_reachable") and health.get("llm_model_available"):
            st.success(f"LLM Ready: `{llm_name}`")
        elif health.get("ollama_reachable"):
            st.warning(f"LLM `{llm_name}` not pulled yet")
        else:
            st.error("Ollama Not Reachable")
    with s3:
        embed_name = health.get("embed_model", "nomic-embed-text")
        if health.get("ollama_reachable") and health.get("embed_model_available"):
            st.success(f"Embeddings Ready: `{embed_name}`")
        elif health.get("ollama_reachable"):
            st.warning(f"Embedding `{embed_name}` not pulled yet")
        else:
            st.error("Embeddings Offline")

    st.divider()
    st.subheader("Quick Semantic Search")
    if not indexed_docs:
        st.info(
            "No indexed documents yet. Visit **Upload Documents** in the sidebar to add PDF, DOCX, or TXT files."
        )
    else:
        with st.form("dashboard_quick_search"):
            q_col, k_col = st.columns([4, 1])
            query = q_col.text_input(
                "Search across all indexed documents",
                placeholder="e.g., What are the payment terms or SLA penalties?",
            )
            top_k = k_col.number_input("Top K", min_value=1, max_value=20, value=5)
            submitted = st.form_submit_button("Search", use_container_width=True)

        if submitted and query.strip():
            with st.spinner("Searching vector index..."):
                try:
                    search_res = client.search(query=query.strip(), top_k=int(top_k))
                    render_sources_panel(
                        search_res.get("results", []),
                        title=f"Top {search_res.get('total_results', 0)} Matching Passages",
                    )
                except BackendAPIError as exc:
                    st.error(str(exc))

    if documents:
        st.divider()
        st.subheader("Recent Documents")
        rows = [
            {
                "Filename": d["filename"],
                "Type": d["file_type"].upper(),
                "Status": d["status"].upper(),
                "Pages": d["page_count"],
                "Chunks": d["chunk_count"],
                "Uploaded": d["created_at"][:19].replace("T", " "),
            }
            for d in documents[:8]
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
