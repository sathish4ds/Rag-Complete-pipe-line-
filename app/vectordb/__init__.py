from __future__ import annotations

from typing import Any

from app.utils.exceptions import VectorDBError
from app.vectordb.base import VectorStoreClient
from app.vectordb.chroma_client import ChromaClient
from app.vectordb.faiss_client import FAISSClient
from app.vectordb.metadata_filter import MetadataFilter
from app.vectordb.qdrant_client import QdrantClient as QdrantClientWrapper
from app.vectordb.weaviate_client import WeaviateClient

_VECTORDB_REGISTRY: dict[str, type[VectorStoreClient]] = {
    "chroma": ChromaClient,
    "faiss": FAISSClient,
    "qdrant": QdrantClientWrapper,
    "weaviate": WeaviateClient,
}


def get_vectordb(name: str, **kwargs: Any) -> VectorStoreClient:
    """Factory function to get a vector DB client by name."""
    client_cls = _VECTORDB_REGISTRY.get(name)
    if client_cls is None:
        raise VectorDBError(
            f"Unknown vector DB: {name}. Available: {list(_VECTORDB_REGISTRY.keys())}"
        )
    return client_cls(**kwargs)


def list_vectordbs() -> list[str]:
    return list(_VECTORDB_REGISTRY.keys())


__all__ = [
    "VectorStoreClient",
    "ChromaClient",
    "FAISSClient",
    "QdrantClientWrapper",
    "WeaviateClient",
    "MetadataFilter",
    "get_vectordb",
    "list_vectordbs",
]
