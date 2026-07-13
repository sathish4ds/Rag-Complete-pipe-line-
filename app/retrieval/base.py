from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.documents import Document

from app.utils.exceptions import RetrievalError


class Retriever(ABC):
    """Abstract base class for retrieval strategies."""

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k

    @abstractmethod
    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        """Retrieve documents for a query."""
        ...

    @abstractmethod
    def retrieve_with_scores(self, query: str, **kwargs: Any) -> list[tuple[Document, float]]:
        """Retrieve documents with relevance scores."""
        ...

    def validate_query(self, query: str) -> None:
        if not query or not query.strip():
            raise RetrievalError("Query cannot be empty")

    def get_retrieval_stats(self, query: str, documents: list[Document]) -> dict[str, Any]:
        return {
            "query": query,
            "num_results": len(documents),
            "strategy": self.__class__.__name__,
        }
