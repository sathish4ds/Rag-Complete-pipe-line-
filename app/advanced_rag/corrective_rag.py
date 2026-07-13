from __future__ import annotations

from typing import Any

import structlog
from langchain_core.documents import Document

from app.llm.base import LLMProvider
from app.prompts.corrective_rag_prompts import (
    ANSWER_CORRECTION_PROMPT,
    RELEVANCE_CHECK_PROMPT,
    WEB_SEARCH_PROMPT,
)
from app.retrieval.base import Retriever

logger = structlog.get_logger(__name__)


class CorrectiveRAG:
    """Corrective RAG: evaluate retrieval relevance, correct if needed."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        web_search_fn: callable | None = None,
        top_k: int = 5,
        relevance_threshold: int = 3,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.web_search_fn = web_search_fn
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold

    def answer(self, question: str, **kwargs: Any) -> dict[str, Any]:
        """Run Corrective RAG pipeline."""
        k = kwargs.get("top_k", self.top_k)
        documents = self.retriever.retrieve(question, top_k=k)

        relevance_scores = self._score_relevance(question, documents)
        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0

        if avg_relevance >= self.relevance_threshold:
            return self._generate_answer(question, documents, relevance_scores)

        corrected_query = self._generate_web_query(question)
        web_results: list[Document] = []
        if self.web_search_fn and corrected_query:
            try:
                web_text = self.web_search_fn(corrected_query)
                web_results = [Document(page_content=web_text, metadata={"source": "web"})]
            except Exception as e:
                logger.warning("web_search_failed", error=str(e))

        all_docs = documents + web_results
        answer = self._generate_with_correction(
            question, documents, all_docs, relevance_scores
        )

        return {
            "answer": answer,
            "documents": all_docs,
            "relevance_scores": relevance_scores,
            "avg_relevance": avg_relevance,
            "corrected_query": corrected_query,
            "web_search_used": bool(web_results),
        }

    def _score_relevance(self, question: str, documents: list[Document]) -> list[int]:
        scores: list[int] = []
        for doc in documents:
            prompt = RELEVANCE_CHECK_PROMPT.format(
                question=question, document=doc.page_content[:500]
            )
            try:
                response = self.llm.generate(prompt).strip()
                scores.append(int(response[0]) if response else 3)
            except Exception:
                scores.append(3)
        return scores

    def _generate_web_query(self, question: str) -> str:
        prompt = WEB_SEARCH_PROMPT.format(question=question)
        try:
            return self.llm.generate(prompt).strip()
        except Exception:
            return question

    def _generate_answer(
        self, question: str, documents: list[Document], scores: list[int]
    ) -> str:
        context = "\n\n".join(d.page_content for d in documents)
        from app.prompts.qa_prompts import QA_PROMPT

        prompt = QA_PROMPT.format(context=context, question=question)
        return self.llm.generate(prompt)

    def _generate_with_correction(
        self,
        question: str,
        original_docs: list[Document],
        all_docs: list[Document],
        scores: list[int],
    ) -> str:
        context = "\n\n".join(d.page_content for d in all_docs)
        context_summary = context[:2000]
        from app.prompts.qa_prompts import QA_PROMPT

        prompt = QA_PROMPT.format(context=context_summary, question=question)
        return self.llm.generate(prompt)
