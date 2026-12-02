"""Document summarization and multi-document comparison view."""

import streamlit as st

from frontend.api_client import BackendAPIError, DocuIntelligenceClient
from frontend.components.sources import render_sources_panel


def render_summaries(client: DocuIntelligenceClient) -> None:
    """Render single/multi-document summarization and comparison tools."""
    st.title("Summaries & Comparison")
    st.caption(
        "Generate executive summaries for individual or multiple documents, or compare documents side-by-side."
    )

    try:
        docs_payload = client.list_documents()
    except BackendAPIError as exc:
        st.error(str(exc))
        return

    indexed_docs = [
        d for d in docs_payload.get("documents", []) if d.get("status") == "indexed"
    ]
    if not indexed_docs:
        st.info("No indexed documents available yet. Upload and index documents first.")
        return

    doc_options = {f"{d['filename']} ({d['page_count']} pages)": d["id"] for d in indexed_docs}

    sum_tab, cmp_tab = st.tabs(["Document Summaries", "Compare Documents"])

    with sum_tab:
        selected_sum_labels = st.multiselect(
            "Select documents to summarize",
            options=list(doc_options.keys()),
            default=list(doc_options.keys())[:1],
            key="summary_doc_select",
        )
        c1, c2 = st.columns([3, 1])
        focus = c1.text_input(
            "Optional summary focus",
            placeholder="e.g., key risks, financial obligations, deadlines",
        )
        force_refresh = c2.checkbox("Force regenerate", value=False)

        if st.button("Generate Summary", type="primary", disabled=not selected_sum_labels):
            doc_ids = [doc_options[lbl] for lbl in selected_sum_labels]
            with st.spinner("Generating summaries with local LLM..."):
                try:
                    result = client.summarize_documents(
                        document_ids=doc_ids,
                        focus=focus.strip() or None,
                        force_refresh=force_refresh,
                    )
                    if result.get("overall_summary"):
                        st.subheader("Overall Executive Summary")
                        st.success(result["overall_summary"])
                        st.divider()

                    st.subheader("Individual Document Summaries")
                    for item in result.get("summaries", []):
                        with st.expander(
                            f"{item['filename']} ({item['page_count']} pages)",
                            expanded=True,
                        ):
                            st.markdown(item["summary"])
                except BackendAPIError as exc:
                    st.error(str(exc))

    with cmp_tab:
        if len(indexed_docs) < 2:
            st.info("Upload at least 2 indexed documents to compare them.")
            return

        selected_cmp_labels = st.multiselect(
            "Select 2 or more documents to compare",
            options=list(doc_options.keys()),
            default=list(doc_options.keys())[:2],
            key="compare_doc_select",
        )
        topic = st.text_input(
            "Comparison focus or criteria",
            value="key themes, agreements, differences, and unique details",
        )
        top_k_per_doc = st.slider("Passages retrieved per document", min_value=2, max_value=8, value=4)

        if st.button(
            "Compare Selected Documents",
            type="primary",
            disabled=len(selected_cmp_labels) < 2,
        ):
            doc_ids = [doc_options[lbl] for lbl in selected_cmp_labels]
            with st.spinner("Retrieving passages and comparing documents..."):
                try:
                    cmp_res = client.compare_documents(
                        document_ids=doc_ids,
                        topic=topic.strip(),
                        top_k_per_doc=int(top_k_per_doc),
                    )
                    st.subheader("Comparison Analysis")
                    st.markdown(cmp_res["comparison"])
                    st.divider()
                    render_sources_panel(
                        cmp_res.get("sources", []),
                        title="Evidence Used for Comparison",
                    )
                except BackendAPIError as exc:
                    st.error(str(exc))
