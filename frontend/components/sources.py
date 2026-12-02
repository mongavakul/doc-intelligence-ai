"""Reusable Source References Panel for displaying retrieved passages and citations."""

from typing import Any

import streamlit as st


def render_sources_panel(
    sources: list[dict[str, Any]],
    citations: list[str] | None = None,
    title: str = "Source References",
) -> None:
    """Render retrieved document passages with document names, pages, and similarity scores."""
    st.subheader(title)

    if citations:
        st.caption("Cited sources: " + " · ".join(citations))

    if not sources:
        st.info("Ask a question or run a search to inspect matching document passages here.")
        return

    for idx, src in enumerate(sources, start=1):
        filename = src.get("filename", "Unknown")
        page_num = src.get("page_number", "?")
        score = float(src.get("score", 0.0))
        chunk_index = src.get("chunk_index", 0)
        text = src.get("text", "")

        header = f"#{idx} · {filename} (p. {page_num}) · Relevance {score:.0%}"
        with st.expander(header, expanded=(idx <= 2)):
            st.progress(min(max(score, 0.0), 1.0))
            st.caption(
                f"Document ID: `{src.get('document_id', '')[:12]}...` | "
                f"Chunk #{chunk_index} | Page {page_num}"
            )
            st.markdown(text)
