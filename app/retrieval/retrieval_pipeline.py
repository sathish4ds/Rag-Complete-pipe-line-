from __future__ import annotations

from typing import Any

import structlog
from langchain_core.documents import Document

from app.retrieval.base import Retriever
from app.utils.exceptions import RetrievalError

logger = structlog.get_logger(__name__)


class RetrievalPipeline:
    """Configurable retrieval pipeline with multiple strategies."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def run(
        self,
        query: str,
        top_k: int | None = None,
        filter: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> RetrievalResult:
        """Execute retrieval and return structured result."""
        try:
            docs_with_scores = self.retriever.retrieve_with_scores(
                query, top_k=top_k or self.retriever.top_k, filter=filter, **kwargs
            )
            documents = [doc for doc, _ in docs_with_scores]
            scores = [score for _, score in docs_with_scores]

            result = RetrievalResult(
                query=query,
                documents=documents,
                scores=scores,
                strategy=self.retriever.__class__.__name__,
            )

            logger.info(
                "retrieval_complete",
                query=query,
                num_results=len(documents),
                strategy=result.strategy,
            )
            return result

        except Exception as e:
            raise RetrievalError(f"Retrieval pipeline failed: {e}")

    def compare_strategies(
        self,
        query: str,
        retrievers: dict[str, Retriever],
        top_k: int = 5,
    ) -> dict[str, RetrievalResult]:
        """Compare multiple retrieval strategies on the same query."""
        results: dict[str, RetrievalResult] = {}
        for name, retriever in retrievers.items():
            try:
                pipeline = RetrievalPipeline(retriever)
                results[name] = pipeline.run(query, top_k=top_k)
            except Exception as e:
                logger.error("strategy_failed", strategy=name, error=str(e))
                results[name] = RetrievalResult(
                    query=query, documents=[], scores=[], strategy=name, error=str(e)
                )
        return results


class RetrievalResult:
    """Structured retrieval result."""

    def __init__(
        self,
        query: str,
        documents: list[Document],
        scores: list[float],
        strategy: str,
        error: str | None = None,
    ) -> None:
        self.query = query
        self.documents = documents
        self.scores = scores
        self.strategy = strategy
        self.error = error

    @property
    def num_results(self) -> int:
        return len(self.documents)

    @property
    def has_results(self) -> bool:
        return len(self.documents) > 0

    @property
    def top_document(self) -> Document | None:
        return self.documents[0] if self.documents else None

    @property
    def top_score(self) -> float | None:
        return self.scores[0] if self.scores else None

    @property
    def avg_score(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "num_results": self.num_results,
            "strategy": self.strategy,
            "scores": self.scores,
            "documents": [
                {
                    "content": doc.page_content[:200],
                    "metadata": doc.metadata,
                }
                for doc in self.documents
            ],
            "error": self.error,
        }

    def __repr__(self) -> str:
        return (
            f"RetrievalResult(query={self.query[:50]!r}, "
            f"num={self.num_results}, strategy={self.strategy})"
        )
