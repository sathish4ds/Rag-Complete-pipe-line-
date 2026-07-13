from __future__ import annotations

import asyncio
from typing import Any

import structlog

from app.embeddings.base import EmbeddingProvider
from app.embeddings.embedding_cache import EmbeddingCache

logger = structlog.get_logger(__name__)


class AsyncEmbedder:
    """Async wrapper for embedding providers with concurrent execution."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        cache: EmbeddingCache | None = None,
        max_concurrency: int = 5,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def embed_text(self, text: str) -> list[float]:
        """Async embed a single text."""
        if self.cache:
            cached = self.cache.get(text, self.provider.model_name)
            if cached is not None:
                return cached

        async with self.semaphore:
            embedding = await self.provider.aembed_text(text)

        if self.cache:
            self.cache.set(text, self.provider.model_name, embedding)

        return embedding

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Async embed multiple texts concurrently."""
        if not texts:
            return []

        if self.cache:
            hits, miss_indices = self.cache.get_batch(texts, self.provider.model_name)
            if not miss_indices:
                return [hits[i] for i in range(len(texts))]

            tasks = [self.embed_text(texts[i]) for i in miss_indices]
            miss_embeddings = await asyncio.gather(*tasks)
            self.cache.set_batch(texts, self.provider.model_name, miss_embeddings, miss_indices)

            result: list[list[float]] = []
            for i in range(len(texts)):
                if i in hits:
                    result.append(hits[i])
                else:
                    idx_in_miss = miss_indices.index(i)
                    result.append(miss_embeddings[idx_in_miss])
            return result

        tasks = [self.embed_text(t) for t in texts]
        return await asyncio.gather(*tasks)

    @property
    def stats(self) -> dict[str, Any]:
        return self.cache.stats if self.cache else {"cache": "disabled"}
