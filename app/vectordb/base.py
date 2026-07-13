from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.documents import Document

from app.embeddings.base import EmbeddingProvider


class VectorStoreClient(ABC):
    """Abstract base class for vector database clients."""

    def __init__(self, collection_name: str, embedding_provider: EmbeddingProvider) -> None:
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider

    @abstractmethod
    def add_documents(self, documents: list[Document]) -> list[str]:
        """Add documents to the vector store. Returns document IDs."""
        ...

    @abstractmethod
    def similarity_search(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[Document]:
        """Search for similar documents."""
        ...

    @abstractmethod
    def similarity_search_with_score(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        """Search for similar documents with relevance scores."""
        ...

    @abstractmethod
    def delete_documents(self, ids: list[str]) -> None:
        """Delete documents by ID."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Return the number of documents in the collection."""
        ...

    @abstractmethod
    def get_all_documents(self) -> list[Document]:
        """Retrieve all documents."""
        ...

    def to_langchain(self):
        """Convert to LangChain vector store interface."""
        raise NotImplementedError

    @abstractmethod
    def persist(self) -> None:
        """Persist the vector store to disk."""
        ...
