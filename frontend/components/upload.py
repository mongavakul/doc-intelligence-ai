"""Document Upload page supporting PDF, DOCX, and TXT files."""

import streamlit as st

from frontend.api_client import BackendAPIError, DocuIntelligenceClient


def render_upload(client: DocuIntelligenceClient) -> None:
    """Render multi-document upload and ingestion configuration page."""
    st.title("Upload Documents")
    st.caption(
        "Upload PDF, DOCX, or TXT files. All text extraction, chunking, and embedding happens 100% locally."
    )

    try:
        current_settings = client.get_settings()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    with st.expander("Ingestion & Chunking Options", expanded=False):
        c1, c2, c3 = st.columns(3)
        chunk_size = c1.number_input(
            "Chunk Size (characters)",
            min_value=200,
            max_value=4000,
            value=int(current_settings.get("chunk_size", 1000)),
            step=100,
        )
        chunk_overlap = c2.number_input(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=1000,
            value=int(current_settings.get("chunk_overlap", 200)),
            step=50,
        )
        auto_process = c3.checkbox("Auto-index immediately", value=True)
        if chunk_overlap >= chunk_size:
            st.warning("Chunk overlap must be smaller than chunk size.")

    max_mb = current_settings.get("max_upload_size_mb", 25)
    uploaded_files = st.file_uploader(
        f"Choose one or more documents (Max {max_mb} MB each)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Drag and drop PDF, DOCX, or TXT files above to begin.")
        return

    st.write(f"**{len(uploaded_files)} file(s) selected:**")
    for f in uploaded_files:
        st.write(f"- `{f.name}` ({f.size / 1024:.1f} KB)")

    disabled = int(chunk_overlap) >= int(chunk_size)
    if st.button("Upload & Index Selected Documents", type="primary", disabled=disabled):
        progress = st.progress(0)
        for idx, file_obj in enumerate(uploaded_files, start=1):
            with st.spinner(f"Processing {file_obj.name}..."):
                try:
                    result = client.upload_document(
                        filename=file_obj.name,
                        content=file_obj.getvalue(),
                        auto_process=auto_process,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                    st.success(
                        f"**{result['filename']}** → Status: `{result['status']}` | "
                        f"Pages: {result['page_count']} | Chunks: {result['chunk_count']}"
                    )
                except BackendAPIError as exc:
                    if exc.status_code == 409:
                        st.warning(f"**{file_obj.name}** skipped: {exc}")
                    else:
                        st.error(f"**{file_obj.name}** failed: {exc}")
            progress.progress(idx / len(uploaded_files))
