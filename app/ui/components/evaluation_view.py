from __future__ import annotations

from typing import Any

import streamlit as st
from langchain_core.documents import Document


def render_evaluation_view(config: dict[str, Any]) -> None:
    """Render evaluation dashboard."""
    st.subheader("RAG Evaluation")

    if st.session_state.get("last_query_result") is None:
        st.info("Ask a question first in the 'Ask Questions' tab to see evaluation.")
        return

    result = st.session_state.last_query_result

    st.markdown(f"**Query:** _{result['query']}_")
    st.markdown(f"**Answer:** {result['answer']}")

    st.divider()
    st.subheader("Retrieved Documents")

    docs = result["documents"]
    if docs:
        total_chars = sum(len(d.page_content) for d in docs)
        st.metric("Documents Retrieved", len(docs))
        st.metric("Total Context Length", f"{total_chars} chars")

        for i, doc in enumerate(docs):
            with st.expander(f"Chunk {i + 1}"):
                st.caption(doc.page_content)
                st.json(doc.metadata)

        st.divider()
        st.subheader("Confidence Analysis")

        col1, col2, col3 = st.columns(3)
        with col1:
            total_chars = sum(len(d.page_content) for d in docs)
            st.metric("Context Size", f"{total_chars} chars")
        with col2:
            st.metric("Retrieval Strategy", result.get("strategy", "dense"))
        with col3:
            num_docs = len(docs)
            st.metric("Chunks Used", num_docs)
    else:
        st.info("No documents retrieved for this query.")

    st.divider()
    st.subheader("Citation Overview")
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        st.caption(f"[{i + 1}] Source: {source} | Page: {page}")
