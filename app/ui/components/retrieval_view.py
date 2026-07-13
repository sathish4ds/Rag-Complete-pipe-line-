from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st
from langchain_core.documents import Document

from app.config.settings import settings
from app.embeddings import get_embedder
from app.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalPipeline,
)
from app.vectordb import get_vectordb


def render_retrieval_view(config: dict[str, Any]) -> None:
    """Render retrieval strategy comparison view."""
    st.subheader("Retrieval Strategy Comparison")

    query = st.text_input("Enter a query to compare strategies:", key="compare_query")

    col1, col2 = st.columns(2)
    with col1:
        strategies = st.multiselect(
            "Strategies to compare",
            ["dense", "bm25", "hybrid"],
            default=["dense", "bm25", "hybrid"],
        )
    with col2:
        top_k = st.slider("Top-K", 1, 20, 5, key="compare_top_k")

    if query and strategies:
        with st.spinner("Running retrieval strategies..."):
            try:
                embedder = get_embedder(config["embedding_provider"])
                vectordb = get_vectordb(
                    config["vector_db"],
                    collection_name=settings.chroma_collection_name,
                    embedding_function=embedder.to_langchain(),
                )

                dense = DenseRetriever(vector_store=vectordb, top_k=top_k)
                bm25 = BM25Retriever(top_k=top_k)
                hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=bm25, top_k=top_k)

                retrievers = {
                    "dense": dense,
                    "bm25": bm25,
                    "hybrid": hybrid,
                }

                pipeline = RetrievalPipeline(dense)
                results = pipeline.compare_strategies(
                    query, {k: retrievers[k] for k in strategies}
                )

                tabs = st.tabs([f"{s.upper()}" for s in results.keys()])
                for tab, (name, result) in zip(tabs, results.items()):
                    with tab:
                        if result.has_results:
                            st.metric("Documents Found", result.num_results)
                            st.metric("Avg Score", f"{result.avg_score:.4f}")
                            for i, doc in enumerate(result.documents):
                                score = result.scores[i] if i < len(result.scores) else 0
                                with st.expander(
                                    f"#{i + 1} (score: {score:.4f})"
                                ):
                                    st.caption(doc.page_content[:500])
                                    st.json(doc.metadata)
                        else:
                            st.info("No results found")

                fig = go.Figure()
                for name, result in results.items():
                    if result.scores:
                        fig.add_trace(
                            go.Bar(
                                name=name,
                                x=[f"#{i + 1}" for i in range(len(result.scores))],
                                y=result.scores,
                            )
                        )
                fig.update_layout(
                    title="Score Distribution by Strategy",
                    xaxis_title="Rank",
                    yaxis_title="Score",
                    barmode="group",
                )
                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Comparison failed: {e}")
