from __future__ import annotations

from typing import Any

from app.reranking.base import Reranker
from app.reranking.cross_encoder_reranker import CrossEncoderReranker
from app.reranking.reranking_pipeline import RerankingPipeline
from app.utils.exceptions import RerankingError

_RERANKER_REGISTRY: dict[str, type[Reranker]] = {
    "cross_encoder": CrossEncoderReranker,
}


def get_reranker(name: str, **kwargs: Any) -> Reranker:
    """Factory function to get a reranker by name."""
    reranker_cls = _RERANKER_REGISTRY.get(name)
    if reranker_cls is None:
        raise RerankingError(
            f"Unknown reranker: {name}. Available: {list(_RERANKER_REGISTRY.keys())}"
        )
    return reranker_cls(**kwargs)


def list_rerankers() -> list[str]:
    return list(_RERANKER_REGISTRY.keys())


__all__ = [
    "Reranker",
    "CrossEncoderReranker",
    "RerankingPipeline",
    "get_reranker",
    "list_rerankers",
]
