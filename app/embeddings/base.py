from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.utils.exceptions import EmbeddingError


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    def __init__(self, model_name: str, dimension: int) -> None:
        self.model_name = model_name
        self.dimension = dimension

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string."""
        ...

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple text strings."""
        ...

    @abstractmethod
    async def aembed_text(self, text: str) -> list[float]:
        """Async embed a single text string."""
        ...

    @abstractmethod
    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        """Async embed multiple text strings."""
        ...

    def validate_embedding(self, embedding: list[float]) -> None:
        """Validate embedding dimensions."""
        if len(embedding) != self.dimension:
            raise EmbeddingError(
                f"Expected dimension {self.dimension}, got {len(embedding)}"
            )

    def to_langchain(self):
        """Convert to LangChain embedding interface."""
        from langchain.embeddings.base import Embeddings as LangChainEmbeddings

        class _Adapter(LangChainEmbeddings):
            def __init__(self, provider: EmbeddingProvider):
                self._provider = provider

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return self._provider.embed_texts(texts)

            def embed_query(self, text: str) -> list[float]:
                return self._provider.embed_text(text)

        return _Adapter(self)
