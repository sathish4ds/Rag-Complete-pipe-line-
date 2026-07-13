from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.retrieval.base import Retriever
from app.utils.exceptions import RetrievalError


class BM25Retriever(Retriever):
    """BM25 sparse retrieval for lexical matching."""

    def __init__(self, top_k: int = 5) -> None:
        super().__init__(top_k)
        self._documents: list[Document] = []
        self._tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def index_documents(self, documents: list[Document]) -> None:
        if not documents:
            raise RetrievalError("No documents to index")
        self._documents = documents
        self._tokenized = [self._tokenize(doc.page_content) for doc in documents]
        self._bm25 = BM25Okapi(self._tokenized)

    def _tokenize(self, text: str) -> list[str]:
        import re
        return re.findall(r"\w+", text.lower())

    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        self.validate_query(query)
        if self._bm25 is None:
            raise RetrievalError("BM25 not indexed. Call index_documents first.")
        k = kwargs.get("top_k", self.top_k)
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self._documents[i] for i in top_indices]

    def retrieve_with_scores(self, query: str, **kwargs: Any) -> list[tuple[Document, float]]:
        self.validate_query(query)
        if self._bm25 is None:
            raise RetrievalError("BM25 not indexed. Call index_documents first.")
        k = kwargs.get("top_k", self.top_k)
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self._documents[i], float(scores[i])) for i in top_indices]
