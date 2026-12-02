"""Document Library management view (inspect, re-index, and delete)."""

import streamlit as st

from frontend.api_client import BackendAPIError, DocuIntelligenceClient


def render_library(client: DocuIntelligenceClient) -> None:
    """Render uploaded document catalog with re-process and delete actions."""
    st.title("Document Library")
    st.caption("Inspect indexed metadata, re-process documents, or remove files and their vectors.")

    try:
        payload = client.list_documents()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    documents = payload.get("documents", [])
    if not documents:
        st.info("Your document library is empty. Upload PDF, DOCX, or TXT files to get started.")
        return

    search_filter = st.text_input(
        "Filter documents by filename", placeholder="Type part of a filename..."
    ).strip().lower()

    filtered = [
        d for d in documents if not search_filter or search_filter in d["filename"].lower()
    ]
    if not filtered:
        st.warning("No documents match your filter.")
        return

    for doc in filtered:
        doc_id = doc["id"]
        status_label = doc["status"].upper()
        badge = "✅" if doc["status"] == "indexed" else ("⚠️" if doc["status"] == "failed" else "⏳")
        with st.container(border=True):
            top_left, top_right = st.columns([4, 2])
            with top_left:
                st.markdown(f"### {badge} {doc['filename']}")
                st.caption(
                    f"ID: `{doc_id}` · Type: `{doc['file_type'].upper()}` · "
                    f"Status: `{status_label}` · Size: {doc['file_size'] / 1024:.1f} KB"
                )
            with top_right:
                b1, b2 = st.columns(2)
                if b1.button("Re-index", key=f"reprocess_{doc_id}", use_container_width=True):
                    with st.spinner(f"Re-indexing {doc['filename']}..."):
                        try:
                            client.process_document(doc_id)
                            st.success(f"Re-indexed {doc['filename']}.")
                            st.rerun()
                        except BackendAPIError as exc:
                            st.error(str(exc))
                if b2.button("Delete", key=f"delete_{doc_id}", type="secondary", use_container_width=True):
                    with st.spinner(f"Deleting {doc['filename']} and vectors..."):
                        try:
                            res = client.delete_document(doc_id)
                            st.success(res.get("message", "Document deleted."))
                            st.rerun()
                        except BackendAPIError as exc:
                            st.error(str(exc))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pages", doc["page_count"])
            m2.metric("Chunks", doc["chunk_count"])
            m3.metric("Characters", f"{doc['character_count']:,}")
            m4.metric("Chunk Config", f"{doc['chunk_size']} / {doc['chunk_overlap']}")

            if doc.get("error_message"):
                st.error(f"Error: {doc['error_message']}")
