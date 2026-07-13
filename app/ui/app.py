from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

st.set_page_config(
    page_title="RAG System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.chunking import get_chunker, list_chunkers
from app.config.settings import settings
from app.embeddings import get_embedder, list_embedders
from app.ingestion import load_document
from app.llm import get_llm
from app.prompts.qa_prompts import QA_PROMPT
from app.retrieval import DenseRetriever, list_retrievers
from app.ui.components.document_upload import render_upload_section
from app.ui.components.evaluation_view import render_evaluation_view
from app.ui.components.retrieval_view import render_retrieval_view
from app.ui.components.sidebar import render_sidebar
from app.utils.exceptions import RAGError
from app.vectordb import get_vectordb, list_vectordbs


def init_session_state() -> None:
    if "documents" not in st.session_state:
        st.session_state.documents = []
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "vectordb" not in st.session_state:
        st.session_state.vectordb = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_query_result" not in st.session_state:
        st.session_state.last_query_result = None


def main() -> None:
    init_session_state()

    st.title(" RAG System")
    st.markdown("Enterprise-grade Retrieval-Augmented Generation")

    config = render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [" Upload & Index", " Ask Questions", "  Retrieval Comparison", "  Evaluation"]
    )

    with tab1:
        documents = render_upload_section()
        if documents:
            st.session_state.documents = documents
            if st.button("Chunk & Index Documents", type="primary", use_container_width=True):
                with st.spinner("Chunking documents..."):
                    chunker = get_chunker(
                        config["chunk_strategy"],
                        chunk_size=config["chunk_size"],
                        chunk_overlap=config["chunk_overlap"],
                    )
                    chunks = chunker.chunk(documents)
                    st.session_state.chunks = chunks
                    st.success(f"Created {len(chunks)} chunks")

                with st.spinner("Indexing into vector database..."):
                    try:
                        embedder = get_embedder(config["embedding_provider"])
                        vectordb = get_vectordb(
                            config["vector_db"],
                            collection_name=settings.chroma_collection_name,
                            persist_directory=settings.get_chroma_persist_dir(),
                            embedding_function=embedder.to_langchain(),
                        )
                        vectordb.add_documents(chunks)
                        st.session_state.vectordb = vectordb
                        st.success(f"Indexed {len(chunks)} chunks into {config['vector_db']}")
                    except RAGError as e:
                        st.error(f"Indexing failed: {e}")

    with tab2:
        if not st.session_state.vectordb:
            st.info("Please upload and index documents first.")
        else:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            if prompt := st.chat_input("Ask a question about your documents..."):
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Retrieving and generating..."):
                        try:
                            embedder = get_embedder(config["embedding_provider"])
                            vectordb = get_vectordb(
                                config["vector_db"],
                                collection_name=settings.chroma_collection_name,
                                embedding_function=embedder.to_langchain(),
                            )
                            retriever = DenseRetriever(
                                vector_store=vectordb, top_k=config["top_k"]
                            )
                            docs = retriever.retrieve(prompt, top_k=config["top_k"])
                            context = "\n\n".join(d.page_content for d in docs)
                            llm = get_llm(config["llm_provider"])
                            qa_prompt = QA_PROMPT.format(context=context, question=prompt)
                            answer = llm.generate(qa_prompt)
                            st.markdown(answer)

                            st.session_state.last_query_result = {
                                "answer": answer,
                                "documents": docs,
                                "query": prompt,
                            }

                            with st.expander("View Retrieved Chunks"):
                                for i, doc in enumerate(docs):
                                    score = doc.metadata.get("score", "N/A")
                                    st.markdown(f"**Chunk {i + 1}** (score: {score})")
                                    st.caption(doc.page_content[:300])
                                    st.divider()

                            st.session_state.messages.append(
                                {"role": "assistant", "content": answer}
                            )
                        except RAGError as e:
                            st.error(f"Query failed: {e}")

    with tab3:
        render_retrieval_view(config)

    with tab4:
        render_evaluation_view(config)


if __name__ == "__main__":
    main()
