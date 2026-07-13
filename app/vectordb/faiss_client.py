from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
from langchain_core.documents import Document

from app.vectordb.base import VectorStoreClient
from app.utils.exceptions import VectorDBError

logger = structlog.get_logger(__name__)


class FAISSClient(VectorStoreClient):
    """FAISS vector database client for local in-memory search."""

    def __init__(
        self,
        collection_name: str = "rag_docs",
        persist_directory: str | None = None,
        embedding_function: Any = None,
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = persist_directory or "data/faiss_db"
        self._embedding_function = embedding_function
        self._store: Any = None

    def _initialize(self) -> Any:
        if self._store is not None:
            return self._store
        try:
            from langchain_community.vectorstores import FAISS

            save_path = Path(self.persist_directory) / self.collection_name
            if save_path.exists():
                try:
                    self._store = FAISS.load_local(
                        str(save_path),
                        self._embedding_function,
                        allow_dangerous_deserialization=True,
                    )
                    logger.info("faiss_loaded", path=str(save_path))
                except Exception:
                    logger.warning("faiss_load_failed, creating new index")
                    self._store = None

            if self._store is None:
                from langchain_core.embeddings import Embeddings as LangChainEmbeddings

                class _DummyEmbeddings(LangChainEmbeddings):
                    def embed_documents(self, texts): return [[0.0]] * len(texts)
                    def embed_query(self, text): return [0.0]

                self._store = FAISS.from_documents(
                    [Document(page_content="init", metadata={})],
                    self._embedding_function or _DummyEmbeddings(),
                )
                logger.info("faiss_initialized")
            return self._store
        except ImportError:
            raise VectorDBError("langchain-community not installed (required for FAISS)")
        except Exception as e:
            raise VectorDBError(f"FAISS initialization failed: {e}")

    @property
    def store(self) -> Any:
        return self._initialize()

    def add_documents(self, documents: list[Document]) -> list[str]:
        try:
            ids = self.store.add_documents(documents)
            self.persist()
            return ids
        except Exception as e:
            raise VectorDBError(f"FAISS add failed: {e}")

    def similarity_search(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[Document]:
        try:
            return self.store.similarity_search(query, k=k, filter=filter)
        except Exception as e:
            raise VectorDBError(f"FAISS search failed: {e}")

    def similarity_search_with_score(
        self, query: str, k: int = 5, filter: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        try:
            return self.store.similarity_search_with_relevance_scores(
                query, k=k, filter=filter
            )
        except Exception as e:
            raise VectorDBError(f"FAISS search with scores failed: {e}")

    def delete_documents(self, ids: list[str]) -> None:
        try:
            self.store.delete(ids)
            self.persist()
        except Exception as e:
            raise VectorDBError(f"FAISS delete failed: {e}")

    def count(self) -> int:
        return self.store.index.ntotal

    def get_all_documents(self) -> list[Document]:
        return []

    def persist(self) -> None:
        save_path = Path(self.persist_directory) / self.collection_name
        save_path.mkdir(parents=True, exist_ok=True)
        self.store.save_local(str(save_path))
        logger.info("faiss_persisted", path=str(save_path))
