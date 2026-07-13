from __future__ import annotations

from typing import Any

import structlog
from langchain_core.documents import Document

from app.reranking.base import Reranker
from app.retrieval.base import Retriever
from app.retrieval.retrieval_pipeline import RetrievalResult

logger = structlog.get_logger(__name__)


class RerankingPipeline:
    """Pipeline: retrieve top-k, then rerank to top-n."""

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        retrieval_k: int = 20,
        final_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.retrieval_k = retrieval_k
        self.final_k = final_k

    def run(self, query: str, **kwargs: Any) -> RetrievalResult:
        """Run retrieve -> rerank pipeline."""
        retrieval_k = kwargs.get("retrieval_k", self.retrieval_k)
        final_k = kwargs.get("final_k", self.final_k)

        initial_docs = self.retriever.retrieve(query, top_k=retrieval_k)

        if not initial_docs:
            return RetrievalResult(
                query=query,
                documents=[],
                scores=[],
                strategy=f"{self.retriever.__class__.__name__}_with_{self.reranker.__class__.__name__}",
            )

        reranked = self.reranker.rerank_with_scores(query, initial_docs, top_k=final_k)

        documents = [doc for doc, _ in reranked]
        scores = [float(score) for _, score in reranked]

        logger.info(
            "reranking_complete",
            query=query,
            initial=len(initial_docs),
            final=len(documents),
        )

        return RetrievalResult(
            query=query,
            documents=documents,
            scores=scores,
            strategy=f"{self.retriever.__class__.__name__}_with_{self.reranker.__class__.__name__}",
        )

    def get_rerank_lift(
        self, query: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Calculate how much reranking improved retrieval."""
        retrieval_k = kwargs.get("retrieval_k", self.retrieval_k)
        initial = self.retriever.retrieve_with_scores(query, top_k=retrieval_k)
        final = self.reranker.rerank_with_scores(
            query, [doc for doc, _ in initial], top_k=self.final_k
        )

        initial_scores = [s for _, s in initial]
        final_scores = [s for _, s in final]

        return {
            "initial_avg_score": sum(initial_scores) / len(initial_scores) if initial_scores else 0,
            "final_avg_score": sum(final_scores) / len(final_scores) if final_scores else 0,
            "score_lift": (
                (sum(final_scores) / len(final_scores) - sum(initial_scores) / len(initial_scores))
                if initial_scores and final_scores
                else 0
            ),
            "initial_count": len(initial),
            "final_count": len(final),
        }
