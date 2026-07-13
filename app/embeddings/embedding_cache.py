from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import diskcache
import structlog

from app.config.settings import settings

logger = structlog.get_logger(__name__)


class EmbeddingCache:
    """Disk-backed LRU cache for embeddings to avoid recomputation."""

    def __init__(self, cache_dir: str | Path | None = None, size_limit: int = 2**30) -> None:
        cache_path = Path(cache_dir or settings.get_cache_dir())
        cache_path.mkdir(parents=True, exist_ok=True)
        self._cache = diskcache.Cache(str(cache_path), size_limit=size_limit)
        self._hit_count = 0
        self._miss_count = 0
        logger.info("embedding_cache_initialized", path=str(cache_path))

    def _make_key(self, text: str, model_name: str, **kwargs: Any) -> str:
        """Generate a deterministic cache key."""
        raw = f"{model_name}:{text}:{json.dumps(kwargs, sort_keys=True)}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, text: str, model_name: str, **kwargs: Any) -> list[float] | None:
        """Get cached embedding if available."""
        key = self._make_key(text, model_name, **kwargs)
        result = self._cache.get(key)
        if result is not None:
            self._hit_count += 1
            return result
        self._miss_count += 1
        return None

    def set(self, text: str, model_name: str, embedding: list[float], **kwargs: Any) -> None:
        """Cache an embedding."""
        key = self._make_key(text, model_name, **kwargs)
        self._cache.set(key, embedding)

    def get_batch(
        self, texts: list[str], model_name: str, **kwargs: Any
    ) -> tuple[dict[int, list[float]], list[int]]:
        """Get batch embeddings. Returns (hits_dict, miss_indices)."""
        hits: dict[int, list[float]] = {}
        miss_indices: list[int] = []
        for i, text in enumerate(texts):
            cached = self.get(text, model_name, **kwargs)
            if cached is not None:
                hits[i] = cached
            else:
                miss_indices.append(i)
        return hits, miss_indices

    def set_batch(
        self, texts: list[str], model_name: str, embeddings: list[list[float]], indices: list[int], **kwargs: Any
    ) -> None:
        """Cache a batch of embeddings at the given indices."""
        for idx, embedding in zip(indices, embeddings):
            self.set(texts[idx], model_name, embedding, **kwargs)

    @property
    def stats(self) -> dict[str, Any]:
        total = self._hit_count + self._miss_count
        hit_rate = self._hit_count / total if total > 0 else 0.0
        return {
            "hits": self._hit_count,
            "misses": self._miss_count,
            "hit_rate": round(hit_rate, 4),
            "cache_size": len(self._cache),
        }

    def close(self) -> None:
        """Close the cache and release file handles."""
        try:
            self._cache.close()
        except Exception:
            pass

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._hit_count = 0
        self._miss_count = 0
        logger.info("embedding_cache_cleared")
