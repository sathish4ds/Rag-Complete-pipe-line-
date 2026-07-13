from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.documents import Document

from app.utils.exceptions import RerankingError


class Reranker(ABC):
    """Abstract base class for reranking strategies."""

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k

    @abstractmethod
    def rerank(self, query: str, documents: list[Document], **kwargs: Any) -> list[Document]:
        """Rerank documents by relevance to query."""
        ...

    @abstractmethod
    def rerank_with_scores(
        self, query: str, documents: list[Document], **kwargs: Any
    ) -> list[tuple[Document, float]]:
        """Rerank and return documents with relevance scores."""
        ...

    def validate(self, documents: list[Document]) -> None:
        if not documents:
            raise RerankingError("No documents to rerank")
