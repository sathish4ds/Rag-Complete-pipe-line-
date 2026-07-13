from __future__ import annotations

import structlog

from app.embeddings.base import EmbeddingProvider
from app.embeddings.embedding_cache import EmbeddingCache
from app.utils.helpers import batch_iterate

logger = structlog.get_logger(__name__)


class BatchEmbeddingProcessor:
    """Process embeddings in batches with caching support."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        cache: EmbeddingCache | None = None,
        batch_size: int = 32,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with batching and optional caching."""
        if not texts:
            return []

        if self.cache is None:
            return self._embed_batches(texts)

        hits, miss_indices = self.cache.get_batch(texts, self.provider.model_name)
        if not miss_indices:
            logger.debug("all_embeddings_cached", count=len(texts))
            return [hits[i] for i in range(len(texts))]

        miss_texts = [texts[i] for i in miss_indices]
        miss_embeddings = self._embed_batches(miss_texts)
        self.cache.set_batch(texts, self.provider.model_name, miss_embeddings, miss_indices)

        result: list[list[float]] = []
        for i in range(len(texts)):
            if i in hits:
                result.append(hits[i])
            else:
                idx_in_miss = miss_indices.index(i)
                result.append(miss_embeddings[idx_in_miss])

        logger.info(
            "batch_embedding_complete",
            total=len(texts),
            cached=len(hits),
            new=len(miss_texts),
        )
        return result

    def _embed_batches(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches."""
        all_embeddings: list[list[float]] = []
        for batch in batch_iterate(texts, self.batch_size):
            batch_embeddings = self.provider.embed_texts(list(batch))
            all_embeddings.extend(batch_embeddings)
        return all_embeddings
