from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from app.retrieval.base import Retriever


class ContextCompressionRetriever(Retriever):
    """Retrieval with built-in context compression via extractive filtering."""

    def __init__(
        self,
        base_retriever: Retriever,
        llm: Any | None = None,
        top_k: int = 5,
        max_tokens: int = 500,
    ) -> None:
        super().__init__(top_k)
        self.base_retriever = base_retriever
        self.llm = llm
        self.max_tokens = max_tokens

    def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        self.validate_query(query)
        k = kwargs.get("top_k", self.top_k)

        base_docs = self.base_retriever.retrieve(query, top_k=k * 2)
        try:
            compressed = self._compress(query, base_docs)
            return compressed[:k]
        except Exception:
            return base_docs[:k]

    def retrieve_with_scores(self, query: str, **kwargs: Any) -> list[tuple[Document, float]]:
        docs = self.retrieve(query, **kwargs)
        return [(doc, 1.0) for doc in docs]

    def _compress(self, query: str, documents: list[Document]) -> list[Document]:
        """Compress documents by extracting relevant sentences only."""
        compressed: list[Document] = []
        query_terms = set(query.lower().split())

        for doc in documents:
            sentences = [s.strip() for s in doc.page_content.replace("\n", " ").split(".") if s.strip()]
            relevant_sentences: list[str] = []
            token_count = 0

            for sent in sentences:
                sent_lower = sent.lower()
                overlap = len(query_terms & set(sent_lower.split()))
                if overlap > 0:
                    sent_tokens = len(sent.split())
                    if token_count + sent_tokens <= self.max_tokens:
                        relevant_sentences.append(sent)
                        token_count += sent_tokens

            if relevant_sentences:
                compressed_text = ". ".join(relevant_sentences) + "."
                compressed.append(
                    Document(
                        page_content=compressed_text,
                        metadata={**doc.metadata, "compressed": True},
                    )
                )

        return compressed or documents
