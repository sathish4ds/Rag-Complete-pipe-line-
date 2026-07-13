from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config.settings import settings
from app.vectordb.base import VectorStoreClient
from app.utils.exceptions import VectorDBError

logger = structlog.get_logger(__name__)


class ChromaClient(VectorStoreClient):
    """Chroma vector database client."""

    def __init__(
        self,
        collection_name: str | None = None,
        persist_directory: str | None = None,
        embedding_function: Any = None,
    ) -> None:
        self.collection_name = collection_name or settings.chroma_collection_name
        self.persist_directory = persist_directory or settings.get_chroma_persist_dir()
        self._embedding_function = embedding_function
        self._store: Chroma | None = None

    def _initialize(self) -> Chroma:
        if self._store is not None:
            return self._store
        try:
            self._store = Chroma(
                collection_name=self.collection_name,
                persist_directory=self.persist_directory,
                embedding_function=self._embedding_function,
            )
            logger.info(
                "chroma_initialized",
                collection=self.collection_name,
                persist_dir=self.persist_directory,
            )
            return self._store
        except Exception as e:
            raise VectorDBError(f"Failed to initialize Chroma: {e}")

    @property
    def store(self) -> Chroma:
        return self._initialize()

    def add_documents(self, documents: list[Document]) -> list[str]:
        try:
            ids = self.store.add_documents(documents)
            self.store.persist()
            logger.info("chroma_documents_added", count=len(documents))
            return ids
        except Exception as e:
            raise VectorDBError(f"Failed to add documents to Chroma: {e}")

    def similarity_search(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[Document]:
        try:
            return self.store.similarity_search(query, k=k, filter=filter)
        except Exception as e:
            raise VectorDBError(f"Chroma search failed: {e}")

    def similarity_search_with_score(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        try:
            return self.store.similarity_search_with_relevance_scores(
                query, k=k, filter=filter
            )
        except Exception as e:
            raise VectorDBError(f"Chroma search with scores failed: {e}")

    def delete_documents(self, ids: list[str]) -> None:
        try:
            self.store.delete(ids)
            self.store.persist()
            logger.info("chroma_documents_deleted", count=len(ids))
        except Exception as e:
            raise VectorDBError(f"Failed to delete documents from Chroma: {e}")

    def count(self) -> int:
        try:
            return self.store._collection.count()
        except Exception as e:
            raise VectorDBError(f"Failed to count Chroma documents: {e}")

    def get_all_documents(self) -> list[Document]:
        try:
            results = self.store.get()
            if not results or not results["documents"]:
                return []
            return [
                Document(page_content=doc, metadata=meta)
                for doc, meta in zip(results["documents"], results["metadatas"])
            ]
        except Exception as e:
            raise VectorDBError(f"Failed to get all documents from Chroma: {e}")

    def persist(self) -> None:
        try:
            self.store.persist()
        except Exception as e:
            raise VectorDBError(f"Failed to persist Chroma: {e}")

    def to_langchain(self):
        return self.store

    def delete_collection(self) -> None:
        try:
            self.store.delete_collection()
            self._store = None
            logger.info("chroma_collection_deleted", collection=self.collection_name)
        except Exception as e:
            raise VectorDBError(f"Failed to delete Chroma collection: {e}")
