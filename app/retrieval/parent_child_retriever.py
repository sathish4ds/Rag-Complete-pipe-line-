from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from app.retrieval.base import Retriever


class ParentChildRetriever(Retriever):
    """Parent-child retrieval: retrieve child chunks and return parent context."""

    def __init__(
        self,
        child_retriever: Retriever,
        top_k: int = 5,
        parent_id_key: str = "parent_id",
    ) -> None:
        super().__init__(top_k)
        self.child_retriever = child_retriever
        self.parent_id_key = parent_id_key
        self._parent_docs: dict[str, Document] = {}

    def index_parents(self, parent_documents: list[Document]) -> None:
        for doc in parent_documents:
            pid = doc.metadata.get(self.parent_id_key, doc.metadata.get("doc_id", str(id(doc))))
            self._parent_docs[pid] = doc

    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)

        child_docs = self.child_retriever.retrieve(query, top_k=k)
        parent_ids_seen: set[str] = set()
        result_docs: list[Document] = []

        for child in child_docs:
            parent_id = child.metadata.get(self.parent_id_key)
            if parent_id and parent_id not in parent_ids_seen:
                parent_ids_seen.add(parent_id)
                parent_doc = self._parent_docs.get(parent_id)
                if parent_doc:
                    result_docs.append(parent_doc)
                else:
                    result_docs.append(child)

        return result_docs[:k]

    def retrieve_with_scores(self, query: str, **kwargs: Any) -> list[tuple[Document, float]]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)

        child_docs = self.child_retriever.retrieve_with_scores(query, top_k=k)
        parent_ids_seen: set[str] = set()
        result_docs: list[tuple[Document, float]] = []

        for child, score in child_docs:
            parent_id = child.metadata.get(self.parent_id_key)
            if parent_id and parent_id not in parent_ids_seen:
                parent_ids_seen.add(parent_id)
                parent_doc = self._parent_docs.get(parent_id)
                if parent_doc:
                    result_docs.append((parent_doc, score))
                else:
                    result_docs.append((child, score))

        return result_docs[:k]
