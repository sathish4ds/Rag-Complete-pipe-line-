from __future__ import annotations

from typing import Any

import structlog
from langchain_core.documents import Document

from app.vectordb.base import VectorStoreClient
from app.utils.exceptions import VectorDBError

logger = structlog.get_logger(__name__)


class WeaviateClient(VectorStoreClient):
    """Weaviate vector database client."""

    def __init__(
        self,
        collection_name: str = "rag_docs",
        url: str | None = None,
        api_key: str | None = None,
        embedding_function: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self.url = url or "http://localhost:8080"
        self.api_key = api_key
        self._embedding_function = embedding_function
        self._store: Any = None

    def _initialize(self) -> Any:
        if self._store is not None:
            return self._store
        try:
            import weaviate
            from weaviate.auth import AuthApiKey
            from langchain_community.vectorstores import Weaviate

            auth = AuthApiKey(api_key=self.api_key) if self.api_key else None
            client = weaviate.Client(url=self.url, auth_client_secret=auth)

            self._store = Weaviate(
                client=client,
                index_name=self.collection_name,
                text_key="text",
                embedding=self._embedding_function,
                by_text=False,
            )
            logger.info(
                "weaviate_initialized",
                collection=self.collection_name,
                url=self.url,
            )
            return self._store
        except ImportError:
            raise VectorDBError("weaviate-client or langchain-community not installed")
        except Exception as e:
            raise VectorDBError(f"Failed to initialize Weaviate: {e}")

    @property
    def store(self) -> Any:
        return self._initialize()

    def add_documents(self, documents: list[Document]) -> list[str]:
        try:
            return self.store.add_documents(documents)
        except Exception as e:
            raise VectorDBError(f"Weaviate add failed: {e}")

    def similarity_search(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[Document]:
        try:
            return self.store.similarity_search(query, k=k, where_filter=filter)
        except Exception as e:
            raise VectorDBError(f"Weaviate search failed: {e}")

    def similarity_search_with_score(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        try:
            return self.store.similarity_search_with_relevance_scores(
                query, k=k, where_filter=filter
            )
        except Exception as e:
            raise VectorDBError(f"Weaviate search with scores failed: {e}")

    def delete_documents(self, ids: list[str]) -> None:
        try:
            self.store.delete(ids)
        except Exception as e:
            raise VectorDBError(f"Weaviate delete failed: {e}")

    def count(self) -> int:
        try:
            return len(self.store.similarity_search("", k=10000))
        except Exception as e:
            raise VectorDBError(f"Weaviate count failed: {e}")

    def get_all_documents(self) -> list[Document]:
        return []

    def persist(self) -> None:
        pass
