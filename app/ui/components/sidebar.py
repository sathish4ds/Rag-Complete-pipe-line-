from __future__ import annotations

from typing import Any

import streamlit as st

from app.chunking import list_chunkers
from app.embeddings import list_embedders
from app.llm import list_llms
from app.vectordb import list_vectordbs


def render_sidebar() -> dict[str, Any]:
    """Render sidebar configuration panel."""
    with st.sidebar:
        st.header(" Configuration")

        st.subheader("Chunking")
        chunk_strategy = st.selectbox(
            "Strategy",
            list_chunkers(),
            index=1,
            help="Chunking strategy for document splitting",
        )
        chunk_size = st.slider(
            "Chunk Size",
            min_value=128,
            max_value=2048,
            value=512,
            step=64,
        )
        chunk_overlap = st.slider(
            "Overlap",
            min_value=0,
            max_value=512,
            value=128,
            step=32,
        )

        st.subheader("Embeddings")
        embedding_provider = st.selectbox(
            "Provider",
            list_embedders(),
            index=0,
        )

        st.subheader("Vector DB")
        vector_db = st.selectbox(
            "Database",
            list_vectordbs(),
            index=0,
        )

        st.subheader("Retrieval")
        top_k = st.slider("Top-K", min_value=1, max_value=50, value=5)

        st.subheader("LLM")
        llm_provider = st.selectbox(
            "Provider",
            list_llms(),
            index=0,
        )

        st.subheader("Reranking")
        use_reranker = st.checkbox("Enable Reranking", value=False)
        rerank_top_k = st.slider(
            "Rerank Initial K",
            min_value=5,
            max_value=100,
            value=20,
            disabled=not use_reranker,
        )

        st.divider()
        st.caption("RAG System v0.1.0")

        return {
            "chunk_strategy": chunk_strategy,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedding_provider": embedding_provider,
            "vector_db": vector_db,
            "top_k": top_k,
            "use_reranker": use_reranker,
            "rerank_top_k": rerank_top_k,
            "llm_provider": llm_provider,
        }
