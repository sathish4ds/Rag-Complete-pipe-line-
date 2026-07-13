from __future__ import annotations

from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    MultiQueryRetriever,
    ParentChildRetriever,
    get_retriever,
    list_retrievers,
)
from app.utils.exceptions import RetrievalError


def test_list_retrievers() -> None:
    retrievers = list_retrievers()
    assert "dense" in retrievers
    assert "bm25" in retrievers
    assert "hybrid" in retrievers
    assert "context_compression" in retrievers
    assert "parent_child" in retrievers
    assert "multi_query" in retrievers


def test_get_retriever_invalid() -> None:
    with pytest.raises(RetrievalError):
        get_retriever("nonexistent")


def test_bm25_retriever(sample_documents: list[Document]) -> None:
    retriever = BM25Retriever(top_k=2)
    retriever.index_documents(sample_documents)
    docs = retriever.retrieve("transformer attention")
    assert len(docs) > 0
    assert len(docs) <= 2


def test_bm25_retriever_not_indexed() -> None:
    retriever = BM25Retriever()
    with pytest.raises(RetrievalError):
        retriever.retrieve("test")


def test_bm25_retriever_with_scores(sample_documents: list[Document]) -> None:
    retriever = BM25Retriever(top_k=2)
    retriever.index_documents(sample_documents)
    results = retriever.retrieve_with_scores("machine learning")
    assert len(results) > 0
    doc, score = results[0]
    assert isinstance(doc, Document)
    assert isinstance(score, float)


def test_empty_query() -> None:
    mock_store = Mock()
    retriever = DenseRetriever(vector_store=mock_store)
    with pytest.raises(RetrievalError):
        retriever.retrieve("")


def test_parent_child_retriever() -> None:
    child_retriever = Mock()
    child_docs = [
        Document(page_content="child 1", metadata={"parent_id": "parent_1"}),
        Document(page_content="child 2", metadata={"parent_id": "parent_2"}),
    ]
    child_retriever.retrieve.return_value = child_docs

    retriever = ParentChildRetriever(child_retriever=child_retriever, top_k=5)
    parent_docs = [
        Document(page_content="parent 1", metadata={"doc_id": "parent_1"}),
        Document(page_content="parent 2", metadata={"doc_id": "parent_2"}),
    ]
    retriever.index_parents(parent_docs)

    results = retriever.retrieve("test query")
    assert len(results) == 2
    assert "parent" in results[0].page_content


def test_dense_retriever_initialization() -> None:
    mock_store = Mock()
    retriever = DenseRetriever(vector_store=mock_store, top_k=10)
    assert retriever.top_k == 10
