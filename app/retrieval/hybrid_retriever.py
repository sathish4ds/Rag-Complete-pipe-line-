from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from app.retrieval.base import Retriever
from app.utils.helpers import normalize_score


class HybridRetriever(Retriever):
    """Hybrid retrieval combining dense (vector) and sparse (BM25) scores."""

    def __init__(
        self,
        dense_retriever: Retriever,
        sparse_retriever: Retriever,
        top_k: int = 5,
        alpha: float = 0.5,
    ) -> None:
        super().__init__(top_k)
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.alpha = alpha

    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)
        alpha = kwargs.get("alpha", self.alpha)

        dense_results = self.dense_retriever.retrieve_with_scores(query, top_k=k * 2)
        sparse_results = self.sparse_retriever.retrieve_with_scores(query, top_k=k * 2)

        return self._fusion(dense_results, sparse_results, k, alpha)

    def retrieve_with_scores(self, query: str, **kwargs: Any) -> list[tuple[Document, float]]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)
        alpha = kwargs.get("alpha", self.alpha)

        dense_results = self.dense_retriever.retrieve_with_scores(query, top_k=k * 2)
        sparse_results = self.sparse_retriever.retrieve_with_scores(query, top_k=k * 2)

        return self._fusion_with_scores(dense_results, sparse_results, k, alpha)

    def _fusion(
        self,
        dense: list[tuple[Document, float]],
        sparse: list[tuple[Document, float]],
        k: int,
        alpha: float,
    ) -> list[Document]:
        return [doc for doc, _ in self._fusion_with_scores(dense, sparse, k, alpha)]

    def _fusion_with_scores(
        self,
        dense: list[tuple[Document, float]],
        sparse: list[tuple[Document, float]],
        k: int,
        alpha: float,
    ) -> list[tuple[Document, float]]:
        scores: dict[str, dict[str, Any]] = {}

        for doc, score in dense:
            doc_id = doc.metadata.get("chunk_index", id(doc))
            if doc_id not in scores:
                scores[doc_id] = {"doc": doc, "dense": 0.0, "sparse": 0.0}
            scores[doc_id]["dense"] = normalize_score(score)

        for doc, score in sparse:
            doc_id = doc.metadata.get("chunk_index", id(doc))
            if doc_id not in scores:
                scores[doc_id] = {"doc": doc, "dense": 0.0, "sparse": 0.0}
            scores[doc_id]["sparse"] = normalize_score(score)

        results = []
        for doc_id, data in scores.items():
            combined = alpha * data["dense"] + (1 - alpha) * data["sparse"]
            results.append((data["doc"], combined))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]
