from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from app.retrieval.base import Retriever
from app.vectordb.base import VectorStoreClient


class DenseRetriever(Retriever):
    """Dense vector similarity retrieval."""

    def __init__(self, vector_store: VectorStoreClient, top_k: int = 5) -> None:
        super().__init__(top_k)
        self.vector_store = vector_store

    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)
        filter_expr = kwargs.get("filter")
        return self.vector_store.similarity_search(query, k=k, filter=filter_expr)

    def retrieve_with_scores(self, query: str, **kwargs: Any) -> list[tuple[Document, float]]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)
        filter_expr = kwargs.get("filter")
        return self.vector_store.similarity_search_with_score(query, k=k, filter=filter_expr)
