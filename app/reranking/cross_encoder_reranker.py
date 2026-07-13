from __future__ import annotations

from typing import Any

import structlog
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.reranking.base import Reranker
from app.utils.exceptions import RerankingError

logger = structlog.get_logger(__name__)


class CrossEncoderReranker(Reranker):
    """Cross-encoder based reranking using sentence-transformers."""

    MODELS = {
        "BAAI/bge-reranker-large": "BAAI/bge-reranker-large",
        "BAAI/bge-reranker-base": "BAAI/bge-reranker-base",
        "cross-encoder/ms-marco-MiniLM-L-6-v2": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "cross-encoder/ms-marco-MiniLM-L-4-v2": "cross-encoder/ms-marco-MiniLM-L-4-v2",
    }

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 5,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        super().__init__(top_k)
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        try:
            self._model = CrossEncoder(model_name, device=device)
            logger.info("cross_encoder_loaded", model=model_name, device=device)
        except Exception as e:
            raise RerankingError(f"Failed to load cross-encoder model: {e}")

    def rerank(self, query: str, documents: list[Document], **kwargs: Any) -> list[Document]:
        return [
            doc for doc, _ in self.rerank_with_scores(query, documents, **kwargs)
        ]

    def rerank_with_scores(
        self, query: str, documents: list[Document], **kwargs: Any
    ) -> list[tuple[Document, float]]:
        self.validate(documents)
        k = kwargs.get("top_k", self.top_k)

        pairs = [[query, doc.page_content] for doc in documents]
        scores = self._model.predict(pairs, batch_size=self.batch_size)

        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return scored_docs[:k]
