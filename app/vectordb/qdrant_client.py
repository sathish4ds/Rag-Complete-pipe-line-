from __future__ import annotations

from typing import Any

import structlog
from langchain_core.documents import Document

from app.vectordb.base import VectorStoreClient
from app.utils.exceptions import VectorDBError

logger = structlog.get_logger(__name__)


class QdrantClient(VectorStoreClient):
    """Qdrant vector database client."""

    def __init__(
        self,
        collection_name: str = "rag_docs",
        url: str | None = None,
        api_key: str | None = None,
        location: str = ":memory:",
        embedding_function: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self.url = url
        self.api_key = api_key
        self.location = location
        self._embedding_function = embedding_function
        self._store: Any = None

    def _initialize(self) -> Any:
        if self._store is not None:
            return self._store
        try:
            from langchain_qdrant import Qdrant

            self._store = Qdrant.from_existing_collection(
                collection_name=self.collection_name,
                embedding=self._embedding_function,
                url=self.url,
                api_key=self.api_key,
                location=self.location,
            )
            logger.info(
                "qdrant_initialized",
                collection=self.collection_name,
                location=self.location,
            )
            return self._store
        except ImportError:
            raise VectorDBError("langchain-qdrant not installed")
        except Exception:
            from qdrant_client import QdrantClient as QClient
            from qdrant_client.http import models
            from langchain_qdrant import Qdrant

            client = QClient(location=self.location, url=self.url, api_key=self.api_key)
            collections = client.get_collections().collections
            if not any(c.name == self.collection_name for c in collections):
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=256,
                        distance=models.Distance.COSINE,
                    ),
                )
                logger.info("qdrant_collection_created", collection=self.collection_name)

            from langchain_core.embeddings import Embeddings as LangChainEmbeddings

            if self._embedding_function is None:
                class _Dummy(LangChainEmbeddings):
                    def embed_documents(self, texts): return [[0.0] * 256]
                    def embed_query(self, text): return [0.0] * 256
                self._embedding_function = _Dummy()

            self._store = Qdrant(
                client=client,
                collection_name=self.collection_name,
                embeddings=self._embedding_function,
            )
            return self._store

    @property
    def store(self) -> Any:
        return self._initialize()

    def add_documents(self, documents: list[Document]) -> list[str]:
        try:
            return self.store.add_documents(documents)
        except Exception as e:
            raise VectorDBError(f"Qdrant add failed: {e}")

    def similarity_search(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[Document]:
        try:
            return self.store.similarity_search(query, k=k, filter=filter)
        except Exception as e:
            raise VectorDBError(f"Qdrant search failed: {e}")

    def similarity_search_with_score(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        try:
            return self.store.similarity_search_with_relevance_scores(
                query, k=k, filter=filter
            )
        except Exception as e:
            raise VectorDBError(f"Qdrant search with scores failed: {e}")

    def delete_documents(self, ids: list[str]) -> None:
        try:
            self.store.delete(ids)
        except Exception as e:
            raise VectorDBError(f"Qdrant delete failed: {e}")

    def count(self) -> int:
        try:
            return self.store.client.count(self.collection_name).count
        except Exception as e:
            raise VectorDBError(f"Qdrant count failed: {e}")

    def get_all_documents(self) -> list[Document]:
        return []

    def persist(self) -> None:
        pass
