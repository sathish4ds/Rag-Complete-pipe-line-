from __future__ import annotations

from typing import Any

from app.embeddings.async_embedder import AsyncEmbedder
from app.embeddings.base import EmbeddingProvider
from app.embeddings.batch_processor import BatchEmbeddingProcessor
from app.embeddings.embedding_cache import EmbeddingCache
from app.embeddings.gemini_embedder import GeminiEmbedder
from app.embeddings.huggingface_embedder import HuggingFaceEmbedder
from app.embeddings.openai_embedder import OpenAIEmbedder
from app.utils.exceptions import EmbeddingError

_EMBEDDER_REGISTRY: dict[str, type[EmbeddingProvider]] = {
    "openai": OpenAIEmbedder,
    "huggingface": HuggingFaceEmbedder,
    "gemini": GeminiEmbedder,
}


def get_embedder(name: str, **kwargs: Any) -> EmbeddingProvider:
    """Factory function to get an embedder by name."""
    embedder_cls = _EMBEDDER_REGISTRY.get(name)
    if embedder_cls is None:
        raise EmbeddingError(
            f"Unknown embedder: {name}. Available: {list(_EMBEDDER_REGISTRY.keys())}"
        )
    return embedder_cls(**kwargs)


def list_embedders() -> list[str]:
    """List available embedder names."""
    return list(_EMBEDDER_REGISTRY.keys())


__all__ = [
    "EmbeddingProvider",
    "OpenAIEmbedder",
    "HuggingFaceEmbedder",
    "GeminiEmbedder",
    "EmbeddingCache",
    "BatchEmbeddingProcessor",
    "AsyncEmbedder",
    "get_embedder",
    "list_embedders",
]
