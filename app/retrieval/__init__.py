from __future__ import annotations

from typing import Any

from app.retrieval.base import Retriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.context_compression_retriever import ContextCompressionRetriever
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.multi_query_retriever import MultiQueryRetriever
from app.retrieval.parent_child_retriever import ParentChildRetriever
from app.retrieval.retrieval_pipeline import RetrievalPipeline
from app.utils.exceptions import RetrievalError

_RETRIEVER_REGISTRY: dict[str, type[Retriever]] = {
    "dense": DenseRetriever,
    "bm25": BM25Retriever,
    "hybrid": HybridRetriever,
    "multi_query": MultiQueryRetriever,
    "parent_child": ParentChildRetriever,
    "context_compression": ContextCompressionRetriever,
}


def get_retriever(name: str, **kwargs: Any) -> Retriever:
    """Factory function to get a retriever by name."""
    retriever_cls = _RETRIEVER_REGISTRY.get(name)
    if retriever_cls is None:
        raise RetrievalError(
            f"Unknown retriever: {name}. Available: {list(_RETRIEVER_REGISTRY.keys())}"
        )
    return retriever_cls(**kwargs)


def list_retrievers() -> list[str]:
    return list(_RETRIEVER_REGISTRY.keys())


__all__ = [
    "Retriever",
    "DenseRetriever",
    "BM25Retriever",
    "HybridRetriever",
    "MultiQueryRetriever",
    "ParentChildRetriever",
    "ContextCompressionRetriever",
    "RetrievalPipeline",
    "get_retriever",
    "list_retrievers",
]
